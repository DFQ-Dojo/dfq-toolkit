"""Post-training quantization: calibrate min-max step sizes on a few images, then evaluate.

uv run python scripts/ptq.py configs/swin_t/ptq.toml [key=value ...]
"""

import argparse
from pathlib import Path

from dfq.common.config import load_config
from dfq.recipes.configs import PtqConfig
from dfq.recipes.run import ptq


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config", type=Path)
    parser.add_argument("overrides", nargs="*", help="dotted.key=value, with a TOML value")
    arguments = parser.parse_args()
    config = load_config(arguments.config, PtqConfig, arguments.overrides)
    stats = ptq(config)
    for name, value in stats.items():
        print(f"{name:16} {value:.4f}")
    print(f"quantized weights in {config.output / 'model.pt'}")


if __name__ == "__main__":
    main()
