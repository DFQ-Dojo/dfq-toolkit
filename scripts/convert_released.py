"""Convert a quantized checkpoint released on Hugging Face (`DFQ-Dojo/<name>/model.safetensors`)
into a dfq state dict, which `evaluate.py` and `qat.py` load through `checkpoint=`.

    uv run python scripts/convert_released.py model.safetensors weights/released/yolo11s-w4a8.pt

See `dfq.models.released` for what changes.
"""

import argparse
from pathlib import Path

import torch

from dfq.models.released import read_safetensors, released_state_dict


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("source", type=Path, help="the released model.safetensors")
    parser.add_argument("target", type=Path)
    arguments = parser.parse_args()
    released = read_safetensors(arguments.source)
    state = released_state_dict(released)
    arguments.target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, arguments.target)
    print(f"wrote {arguments.target}: {len(state)} entries")


if __name__ == "__main__":
    main()
