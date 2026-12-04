import json
import struct
import tempfile
import unittest
from pathlib import Path

import torch
from torch import Tensor

from dfq.models.released import read_safetensors, released_state_dict, renamed
from dfq.models.yolo.yolo11 import YoloDetector, yolo11_network
from dfq.quant import Method, QuantConfig, quantize

NAMES = {torch.float16: "F16", torch.float32: "F32", torch.int64: "I64"}


def write_safetensors(path: Path, tensors: dict[str, Tensor]) -> None:
    header: dict[str, object] = {}
    chunks = []
    offset = 0
    for name, tensor in tensors.items():
        data = tensor.contiguous().numpy().tobytes()
        header[name] = {
            "dtype": NAMES[tensor.dtype],
            "shape": list(tensor.shape),
            "data_offsets": [offset, offset + len(data)],
        }
        chunks.append(data)
        offset += len(data)
    encoded = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"".join(chunks))


def old_format(state: dict[str, object]) -> dict[str, Tensor]:
    """What the old code released for a dfq state dict: float16, a `model.` prefix, step sizes as
    `scale_input` and `scale_weight`, no offsets or quantizer state."""
    released = {}
    for name, value in state.items():
        if name.endswith((".offset", "._extra_state")):
            continue
        assert isinstance(value, Tensor)
        name = name.replace(".input_quantizer.scale", ".scale_input")
        name = name.replace(".weight_quantizer.scale", ".scale_weight")
        released["model." + name] = value.half() if value.is_floating_point() else value
    return released


def quantized_yolo11() -> YoloDetector:
    detector = YoloDetector(yolo11_network("n"))
    config = QuantConfig(method=Method.LSQ, weight_bits=4, activation_bits=8)
    quantize(detector.network, config, detector.quant_scope())
    return detector


class ReleasedTest(unittest.TestCase):
    def test_round_trip_through_the_released_format(self) -> None:
        torch.manual_seed(0)
        source = quantized_yolo11()
        images = torch.rand(1, 3, 64, 64)
        source.network.eval()
        with torch.no_grad():
            source.network(images)  # starts every quantizer
        # Deep layers of an untrained network see near-zero inputs, so some step sizes start
        # near 1e-10, which float16 rounds to zero. Trained released step sizes are far larger.
        for name, parameter in source.network.named_parameters():
            if name.endswith("_quantizer.scale"):
                parameter.data.clamp_(min=1e-3)
        expected_state = old_format(source.network.state_dict())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.safetensors"
            write_safetensors(path, expected_state)
            released = read_safetensors(path)
        for name, tensor in expected_state.items():
            self.assertTrue(torch.equal(released[name], tensor), name)
        target = quantized_yolo11()
        target.network.load_state_dict(released_state_dict(released))
        # Both networks now hold the same float16-rounded values, so they must agree exactly.
        source.network.load_state_dict(released_state_dict(expected_state))
        target.network.eval()
        with torch.no_grad():
            expected, _ = source.network(images)
            found, _ = target.network(images)
        self.assertTrue(torch.equal(found, expected))

    def test_mmdetection_names(self) -> None:
        name = renamed("model.neck.fpn_convs.0.conv.scale_weight", mmdet=True)
        self.assertEqual(name, "backbone.fpn.layer_blocks.0.0.weight_quantizer.scale")
        name = renamed("model.backbone.patch_embed.projection.scale_input", mmdet=True)
        self.assertEqual(name, "backbone.body.patch_embed.projection.input_quantizer.scale")
        released = {"model.backbone.patch_embed.projection.scale_input": torch.ones(())}
        state = released_state_dict(released)
        quantizer = "backbone.body.patch_embed.projection.input_quantizer"
        started = {"started": True, "fixed_grad_factor": 0.0}
        self.assertEqual(state[f"{quantizer}._extra_state"], started)
        self.assertTrue(torch.equal(state[f"{quantizer}.offset"], torch.zeros(1)))  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
