"""The `dfq` command: one subcommand per stage, plus the checkpoint converter.

    dfq labels configs/labels/one_box.toml [key=value ...]
    dfq generate configs/resnet50/generate.toml [key=value ...]
    dfq psaq configs/baselines/psaq.toml [key=value ...]
    dfq qat configs/resnet50/qat_ours.toml [key=value ...]
    dfq ptq configs/swin_t/ptq.toml [key=value ...]
    dfq evaluate configs/resnet50/evaluate.toml [key=value ...] [--output stats.json]
    dfq convert yolo11s.pt weights/yolo11s.pt [--yolov5]

Each stage loads its config record from the TOML file, applies the `dotted.key=value` overrides,
and runs its recipe. For several GPUs, start the command with
`torchrun --nproc-per-node 8 --no-python dfq qat ...`.
"""

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path

import torch

from dfq.common import distributed
from dfq.common.config import load_config
from dfq.models.yolo.checkpoints import MODULE_PATHS, YOLOV5_PATHS, plain_checkpoint
from dfq.recipes.configs import (
    EvaluateConfig,
    GenerateConfig,
    LabelsConfig,
    PsaqConfig,
    PtqConfig,
    QatConfig,
)
from dfq.recipes.run import evaluate, generate, make_labels, psaq, ptq, qat


def print_stats(stats: dict[str, float]) -> None:
    for name, value in stats.items():
        print(f"{name:16} {value:.4f}")


def run_labels(arguments: argparse.Namespace) -> None:
    config = load_config(arguments.config, LabelsConfig, arguments.overrides)
    count = make_labels(config)
    print(f"wrote {count} images' labels to {config.output}")


def run_generate(arguments: argparse.Namespace) -> None:
    config = load_config(arguments.config, GenerateConfig, arguments.overrides)
    count = generate(config)
    print(f"{config.output} holds {count} images")


def run_psaq(arguments: argparse.Namespace) -> None:
    config = load_config(arguments.config, PsaqConfig, arguments.overrides)
    count = psaq(config)
    print(f"{config.output} holds {count} images")


def run_qat(arguments: argparse.Namespace) -> None:
    config = load_config(arguments.config, QatConfig, arguments.overrides)
    result = qat(config)
    if distributed.is_main():
        print(f"best box mAP {result['best_bbox_mAP']:.4f}; weights in {config.output}")


def run_ptq(arguments: argparse.Namespace) -> None:
    config = load_config(arguments.config, PtqConfig, arguments.overrides)
    stats = ptq(config)
    print_stats(stats)
    print(f"quantized weights in {config.output / 'model.pt'}")


def run_evaluate(arguments: argparse.Namespace) -> None:
    config = load_config(arguments.config, EvaluateConfig, arguments.overrides)
    stats = evaluate(config, arguments.output)
    if distributed.is_main():
        print_stats(stats)


def run_convert(arguments: argparse.Namespace) -> None:
    mapping = YOLOV5_PATHS if arguments.yolov5 else MODULE_PATHS
    plain = plain_checkpoint(arguments.source, mapping)
    arguments.target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(plain, arguments.target)
    scale = plain["yaml"].get("scale")
    tensors = len(plain["state_dict"])
    print(f"wrote {arguments.target}: scale {scale}, {tensors} tensors")


type Run = Callable[[argparse.Namespace], None]


def add_config_arguments(parser: argparse.ArgumentParser, run: Run) -> None:
    parser.add_argument("config", type=Path)
    parser.add_argument("overrides", nargs="*", help="dotted.key=value, with a TOML value")
    parser.set_defaults(run=run)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dfq", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(required=True, metavar="command")
    labels_command = commands.add_parser("labels", help="write a label set")
    add_config_arguments(labels_command, run_labels)
    generate_command = commands.add_parser("generate", help="Stage I: generate calibration images")
    add_config_arguments(generate_command, run_generate)
    psaq_command = commands.add_parser("psaq", help="generate the PSAQ-ViT baseline's images")
    add_config_arguments(psaq_command, run_psaq)
    qat_command = commands.add_parser("qat", help="Stage II: quantization-aware training")
    add_config_arguments(qat_command, run_qat)
    ptq_command = commands.add_parser("ptq", help="post-training quantization with min-max steps")
    add_config_arguments(ptq_command, run_ptq)
    evaluate_command = commands.add_parser("evaluate", help="evaluate on COCO")
    add_config_arguments(evaluate_command, run_evaluate)
    evaluate_command.add_argument("--output", type=Path, help="statistics JSON file")
    convert_command = commands.add_parser(
        "convert", help="convert a pickled Ultralytics or YOLOv5 checkpoint to a plain dfq one"
    )
    convert_command.add_argument("source", type=Path)
    convert_command.add_argument("target", type=Path)
    convert_command.add_argument("--yolov5", action="store_true", help="a YOLOv5 source")
    convert_command.set_defaults(run=run_convert)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    arguments = parser.parse_args(argv)
    arguments.run(arguments)


if __name__ == "__main__":
    main()
