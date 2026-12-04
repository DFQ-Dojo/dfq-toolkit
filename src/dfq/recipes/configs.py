"""The config records that the TOML files in `configs/` hold, one per script."""

from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from dfq.distill import DistillConfig
from dfq.quant import Method, QuantConfig
from dfq.synthesis import GenerationConfig
from dfq.training import TrainConfig


class Family(StrEnum):
    RESNET50 = "resnet50"
    SWIN_T = "swin_t"
    SWIN_S = "swin_s"
    DEIT_T = "deit_t"
    DEIT_S = "deit_s"
    YOLO11N = "yolo11n"
    YOLO11S = "yolo11s"
    YOLO11M = "yolo11m"
    YOLO11L = "yolo11l"
    YOLO11X = "yolo11x"
    YOLOV5N = "yolov5n"
    YOLOV5S = "yolov5s"
    YOLOV5M = "yolov5m"
    YOLOV5L = "yolov5l"
    YOLOV5X = "yolov5x"


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelConfig(Record):
    """A detector family and its weights. `image_size` scales YOLOv5's objectness loss."""

    family: Family
    weights: Path
    image_size: int = 640


class CocoData(Record):
    """COCO images and an annotation file; `limit` keeps the first images, as baselines need."""

    kind: Literal["coco"] = "coco"
    images: Path
    annotations: Path
    limit: int | None = None


class SyntheticData(Record):
    """One or more synthetic sets, such as the parts that several GPUs generated."""

    kind: Literal["synthetic"] = "synthetic"
    directories: tuple[Path, ...]
    limit: int | None = None


class ResizeConfig(Record):
    """Resizing of real images. Mask R-CNN: a random shorter side from `short_sides`, at most
    `long_side`. YOLO: a letterbox of `image_size`. Both flip with probability `flip`."""

    short_sides: tuple[int, ...] = (800,)
    long_side: int = 1333
    image_size: int = 640
    flip: float = 0.0


class LabelsConfig(Record):
    """A label set. For `coco`, `letterbox` normalizes boxes to the image's letterbox square, and
    `shuffle` orders the images randomly with `seed`, so a generation's first `count` labels are
    a random sample."""

    source: Literal["one_box", "coco"]
    output: Path
    count: int = 0
    num_classes: int = 80
    seed: int = 0
    annotations: Path | None = None
    letterbox: bool = False
    shuffle: bool = False


class GenerateConfig(Record):
    """Generate `count` images of `size` (height, width) from a label set.

    To use several GPUs, start one process per GPU with its own `shard_index` and `output`; each
    takes every `shard_count`-th label. A rerun skips the batches its output already holds.
    """

    model: ModelConfig
    labels: Path
    output: Path
    size: tuple[int, int]
    batch_size: int
    count: int
    shard_index: int = 0
    shard_count: int = 1
    seed: int = 0
    device: str = "cuda"
    verify: bool = True
    generation: GenerationConfig


class PsaqConfig(Record):
    """The PSAQ-ViT baseline's image generation; see `dfq.baselines.psaq`."""

    weights: Path
    output: Path
    count: int
    batch_size: int
    steps: int = 500
    load_final_norm: bool = False
    seed: int = 0
    device: str = "cuda"


class QatConfig(Record):
    model: ModelConfig
    quant: QuantConfig
    data: Annotated[CocoData | SyntheticData, Field(discriminator="kind")]
    resize: ResizeConfig = ResizeConfig()
    validation: CocoData
    output: Path
    batch_size: int
    workers: int = 4
    device: str = "cuda"
    seed: int = 0
    distill: DistillConfig | None = None
    train: TrainConfig
    resume: bool = False

    @field_validator("quant")
    @classmethod
    def trainable(cls, quant: QuantConfig) -> QuantConfig:
        if quant.method is Method.MINMAX:
            raise ValueError("minmax has no trainable step sizes; run scripts/ptq.py instead")
        return quant


class PtqConfig(Record):
    """Post-training quantization: calibrate min-max step sizes on the first `images` images of
    `data`, one at a time, then evaluate on `validation`. `quant.method` must be `minmax`."""

    model: ModelConfig
    quant: QuantConfig
    data: Annotated[CocoData | SyntheticData, Field(discriminator="kind")]
    images: int = Field(default=32, ge=1)
    validation: CocoData
    output: Path
    workers: int = 4
    device: str = "cuda"

    @field_validator("quant")
    @classmethod
    def minmax(cls, quant: QuantConfig) -> QuantConfig:
        if quant.method is not Method.MINMAX:
            raise ValueError("post-training quantization needs quant.method = minmax")
        return quant


class EvaluateConfig(Record):
    """`checkpoint` is a dfq checkpoint or a released `.safetensors` file; `released` names a
    released checkpoint, `DFQ-Dojo/<released>` on Hugging Face, to download instead."""

    model: ModelConfig
    quant: QuantConfig | None = None
    checkpoint: Path | None = None
    released: str | None = None
    validation: CocoData
    batch_size: int = 1
    workers: int = 4
    device: str = "cuda"

    @model_validator(mode="after")
    def one_source(self) -> EvaluateConfig:
        if self.checkpoint is not None and self.released is not None:
            raise ValueError("set checkpoint or released, not both")
        if (self.checkpoint is not None or self.released is not None) and self.quant is None:
            raise ValueError("a quantized checkpoint needs quant")
        return self
