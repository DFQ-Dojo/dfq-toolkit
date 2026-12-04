"""Download and read the quantized checkpoints released on Hugging Face under `DFQ-Dojo/`.

The old code wrote each released `model.safetensors` from its own quantized network. Three things
differ from a dfq state dict:

- Names carry an extra `model.` prefix. Mask R-CNN files use MMDetection names, which become
  torchvision's, with the background class moved first, as `mmdet_parts.convert_state_dict` does.
- Each quantized layer stores its step sizes as `scale_input` and `scale_weight`. dfq names them
  `input_quantizer.scale` and `weight_quantizer.scale`, and also saves the LSQ offset and whether
  the quantizer has started. Without `started`, the first forward pass would replace the trained
  step sizes with fresh ones.
- Tensors are float16.

`download_released` fetches a file over HTTPS and `read_safetensors` parses its format directly,
so no extra dependency is needed.
"""

import json
import os
import struct
import urllib.request
from pathlib import Path

import torch
from torch import Tensor

from dfq.models.maskrcnn.mmdet_parts import background_first
from dfq.models.maskrcnn.mmdet_parts import renamed as mmdet_renamed

DTYPES = {"F16": torch.float16, "F32": torch.float32, "I64": torch.int64}
STEP_SIZES = {".scale_input": ".input_quantizer.scale", ".scale_weight": ".weight_quantizer.scale"}
HUB = "https://huggingface.co/DFQ-Dojo"


def download_released(name: str, folder: Path) -> Path:
    """`DFQ-Dojo/<name>/model.safetensors`, downloaded into `folder` unless it is already there.
    Each process writes its own partial file, so parallel ranks never corrupt the result."""
    path = folder / f"{name}.safetensors"
    if path.exists():
        return path
    folder.mkdir(parents=True, exist_ok=True)
    partial = folder / f"{name}.{os.getpid()}.part"
    url = f"{HUB}/{name}/resolve/main/model.safetensors"
    urllib.request.urlretrieve(url, partial)
    partial.replace(path)
    return path


def read_safetensors(path: Path) -> dict[str, Tensor]:
    """The tensors of a safetensors file: an 8-byte header length, a JSON header, the data."""
    data = path.read_bytes()
    size = struct.unpack("<Q", data[:8])[0]
    header = json.loads(data[8 : 8 + size])
    header.pop("__metadata__", None)
    body = bytearray(data[8 + size :])
    tensors = {}
    for name, entry in header.items():
        start, end = entry["data_offsets"]
        dtype = DTYPES[entry["dtype"]]
        if end > start:
            flat = torch.frombuffer(body[start:end], dtype=dtype)
        else:
            flat = torch.empty(0, dtype=dtype)
        tensors[name] = flat.reshape(entry["shape"]).clone()
    return tensors


def renamed(name: str, mmdet: bool) -> str:
    """The dfq name of a released tensor."""
    name = name.removeprefix("model.")
    for old, new in STEP_SIZES.items():
        if name.endswith(old):
            layer = name.removesuffix(old)
            if mmdet:
                layer = mmdet_renamed(layer + ".weight").removesuffix(".weight")
            return layer + new
    return mmdet_renamed(name) if mmdet else name


def released_state_dict(released: dict[str, Tensor]) -> dict[str, object]:
    """A dfq state dict for the quantized detector, in float32, with every quantizer started.
    The released files are all LSQ, which ignores `fixed_grad_factor`; it is set to zero."""
    mmdet = any(name.startswith("model.backbone.") for name in released)
    state: dict[str, object] = {}
    for name, tensor in released.items():
        value = tensor.float() if tensor.is_floating_point() else tensor
        if name.endswith(tuple(STEP_SIZES)):
            value = value.reshape(1)
        target = renamed(name, mmdet)
        state[target] = background_first(target, value) if mmdet else value
    scales = [name for name in state if name.endswith("_quantizer.scale")]
    quantizers = [name.removesuffix(".scale") for name in scales]
    for quantizer in quantizers:
        state[f"{quantizer}.offset"] = torch.zeros(1)
        state[f"{quantizer}._extra_state"] = {"started": True, "fixed_grad_factor": 0.0}
    return state
