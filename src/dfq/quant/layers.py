"""Quantizers and the convolution and linear layers that use them.

A `LearnedStepQuantizer` sets its step size from the first tensor it sees:
`scale = 2 * mean(|x|) / sqrt(qp) + 1e-10`, as both papers recommend. Afterwards it keeps the step
size positive by taking its absolute value before each use. Whether it has started, and the
LSQ+ gradient factor fixed on the first batch, are saved with the state dict, so a loaded
quantization-aware checkpoint keeps its trained step sizes.

A `MinMaxQuantizer` is for post-training quantization (PTQ): while it calibrates, it records the
smallest and largest values it sees and sets a symmetric step size from them; weights get one step
size per output channel, inputs one per tensor. `finish_calibration` freezes the step sizes.

`QuantConv2d` and `QuantLinear` quantize their input and their weight, then run the ordinary
operation. They subclass the float layer, so the weight and bias keep their state-dict names.
"""

from enum import StrEnum
from typing import Any

import torch
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field
from torch import Tensor, nn

from dfq.quant.functions import (
    Rounding,
    fixed_step_quantize,
    integer_range,
    learned_step_quantize,
    lsq_grad_factor,
)


class Method(StrEnum):
    LSQ = "lsq"
    LSQ_PLUS = "lsq+"
    MINMAX = "minmax"


class QuantConfig(BaseModel):
    """How to quantize: the method and the bit widths. 32 bits leaves a tensor in float."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    method: Method
    weight_bits: int = Field(ge=2, le=32)
    activation_bits: int = Field(ge=2, le=32)


ROUNDING = {Method.LSQ: Rounding.HALF_EVEN, Method.LSQ_PLUS: Rounding.HALF_AWAY}


class LearnedStepQuantizer(nn.Module):
    """Fake-quantize a tensor to signed `bits`-bit integers with a learned step size.

    With `learn_offset`, the quantizer also learns the LSQ+ offset; otherwise the offset is zero.
    """

    def __init__(self, bits: int, method: Method, learn_offset: bool) -> None:
        super().__init__()
        self.bits = bits
        self.method = method
        self.qn, self.qp = integer_range(bits, signed=True)
        self.scale = nn.Parameter(torch.ones(1))
        offset = torch.zeros(1)
        if learn_offset:
            self.offset: Tensor = nn.Parameter(offset)
        else:
            self.register_buffer("offset", offset)
        self.started = False
        self.fixed_grad_factor = 0.0

    def get_extra_state(self) -> dict[str, Any]:
        return {"started": self.started, "fixed_grad_factor": self.fixed_grad_factor}

    def set_extra_state(self, state: dict[str, Any]) -> None:
        self.started = state["started"]
        self.fixed_grad_factor = state["fixed_grad_factor"]

    def start(self, x: Tensor) -> None:
        initial = 2 * x.detach().abs().mean() / self.qp**0.5 + 1e-10
        self.scale.data.copy_(initial)
        self.fixed_grad_factor = lsq_grad_factor(x, self.qp)
        self.started = True

    def grad_factor(self, x: Tensor) -> float:
        if self.method is Method.LSQ:
            return lsq_grad_factor(x, self.qp)
        return self.fixed_grad_factor

    def forward(self, x: Tensor) -> Tensor:
        if self.bits == 32:
            return x
        if self.started:
            self.scale.data.abs_()
        else:
            self.start(x)
        grad_factor = self.grad_factor(x)
        rounding = ROUNDING[self.method]
        return learned_step_quantize(
            x, self.scale, self.offset, self.qn, self.qp, grad_factor, rounding
        )

    def extra_repr(self) -> str:
        return f"bits={self.bits}, method={self.method}"


class MinMaxQuantizer(nn.Module):
    """Fake-quantize a tensor to signed `bits`-bit integers with a step size from its range.

    While `calibrating`, each call widens the running minimum and maximum, which always include
    zero, and sets `scale = max(|minimum|, |maximum|) / qp + 1e-10`. With `channels > 1`, each slice
    along the first dimension (a weight's output channel) has its own range and step size.
    """

    minimum: Tensor
    maximum: Tensor
    scale: Tensor

    def __init__(self, bits: int, channels: int) -> None:
        super().__init__()
        self.bits = bits
        self.channels = channels
        self.qn, self.qp = integer_range(bits, signed=True)
        self.register_buffer("minimum", torch.zeros(channels))
        self.register_buffer("maximum", torch.zeros(channels))
        self.register_buffer("scale", torch.ones(channels))
        self.calibrating = True

    def get_extra_state(self) -> dict[str, Any]:
        return {"calibrating": self.calibrating}

    def set_extra_state(self, state: dict[str, Any]) -> None:
        self.calibrating = state["calibrating"]

    def observe(self, x: Tensor) -> None:
        values = x.detach().flatten(1) if self.channels > 1 else x.detach().reshape(1, -1)
        smallest = values.amin(dim=1).clamp(max=0)
        largest = values.amax(dim=1).clamp(min=0)
        self.minimum.copy_(torch.minimum(self.minimum, smallest))
        self.maximum.copy_(torch.maximum(self.maximum, largest))
        bound = torch.maximum(self.minimum.abs(), self.maximum)
        self.scale.copy_(bound / self.qp + 1e-10)

    def forward(self, x: Tensor) -> Tensor:
        if self.bits == 32:
            return x
        if self.calibrating:
            self.observe(x)
        shape = (-1,) + (1,) * (x.dim() - 1) if self.channels > 1 else (1,)
        return fixed_step_quantize(x, self.scale.view(shape), self.qn, self.qp)

    def extra_repr(self) -> str:
        return f"bits={self.bits}, channels={self.channels}"


type Quantizer = LearnedStepQuantizer | MinMaxQuantizer


def input_quantizer(config: QuantConfig) -> Quantizer:
    if config.method is Method.MINMAX:
        return MinMaxQuantizer(config.activation_bits, channels=1)
    learn_offset = config.method is Method.LSQ_PLUS
    return LearnedStepQuantizer(config.activation_bits, config.method, learn_offset)


def weight_quantizer(config: QuantConfig, channels: int) -> Quantizer:
    if config.method is Method.MINMAX:
        return MinMaxQuantizer(config.weight_bits, channels)
    return LearnedStepQuantizer(config.weight_bits, config.method, learn_offset=False)


def finish_calibration(network: nn.Module) -> int:
    """Freeze the step sizes of every `MinMaxQuantizer` in `network`; return how many."""
    quantizers = [m for m in network.modules() if isinstance(m, MinMaxQuantizer)]
    for quantizer in quantizers:
        quantizer.calibrating = False
    return len(quantizers)


class QuantConv2d(nn.Conv2d):
    input_quantizer: Quantizer
    weight_quantizer: Quantizer

    def forward(self, x: Tensor) -> Tensor:
        quantized_input = self.input_quantizer(x)
        quantized_weight = self.weight_quantizer(self.weight)
        return self._conv_forward(quantized_input, quantized_weight, self.bias)


class QuantLinear(nn.Linear):
    input_quantizer: Quantizer
    weight_quantizer: Quantizer

    def forward(self, x: Tensor) -> Tensor:
        quantized_input = self.input_quantizer(x)
        quantized_weight = self.weight_quantizer(self.weight)
        return F.linear(quantized_input, quantized_weight, self.bias)


def pair(values: tuple[int, ...]) -> tuple[int, int]:
    return values[0], values[1]


def quantized_conv(conv: nn.Conv2d, config: QuantConfig) -> QuantConv2d:
    """Return a quantized convolution that shares `conv`'s weight and bias."""
    padding = conv.padding if isinstance(conv.padding, str) else pair(conv.padding)
    quantized = QuantConv2d(
        conv.in_channels,
        conv.out_channels,
        pair(conv.kernel_size),
        stride=pair(conv.stride),
        padding=padding,
        dilation=pair(conv.dilation),
        groups=conv.groups,
        bias=conv.bias is not None,
        padding_mode=conv.padding_mode,
        device=conv.weight.device,
    )
    quantized.weight = conv.weight
    quantized.bias = conv.bias
    quantized.input_quantizer = input_quantizer(config).to(conv.weight.device)
    quantized.weight_quantizer = weight_quantizer(config, conv.out_channels).to(conv.weight.device)
    return quantized


def quantized_linear(linear: nn.Linear, config: QuantConfig) -> QuantLinear:
    """Return a quantized linear layer that shares `linear`'s weight and bias."""
    quantized = QuantLinear(
        linear.in_features,
        linear.out_features,
        bias=linear.bias is not None,
        device=linear.weight.device,
    )
    quantized.weight = linear.weight
    quantized.bias = linear.bias
    quantized.input_quantizer = input_quantizer(config).to(linear.weight.device)
    channels = linear.out_features
    quantized.weight_quantizer = weight_quantizer(config, channels).to(linear.weight.device)
    return quantized
