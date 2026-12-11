<div align="center">

# Task-Specific Zero-shot Quantization-Aware Training 				for Object Detection

[![License](https://img.shields.io/badge/License-AGPL--3.0-blue?style=flat-square)](LICENSE)
[![Paper](https://img.shields.io/badge/Paper-arXiv-red?style=flat-square&logo=arxiv)](https://arxiv.org/abs/2507.16782)
[![Website](https://img.shields.io/badge/Project-Website-brightgreen?style=flat-square&logo=googlechrome)](https://dfq-dojo.github.io/dfq-toolkit-webpage/)

</div>

> [!NOTE]
> 📢 **Unified and Extensible!** This repo offers a **plug-and-play** *Zero-Shot QAT* framework for four major object detection backbones — **YOLOv5**, **YOLO11**, **Mask R-CNN**, and **ViT**. Ideal for **researchers** and **practitioners** looking to build on a **robust** and **versatile foundation**.
>
> 🔥 **Accepted at ICCV 2025!**
>

## Overview

We introduce a novel framework that enables task-specific zero-shot quantization of object detection networks, ensuring high performance even in the absence of real data or retraining resources.

Our contributions are threefold:

- **Diagnosing the Limitations of Task-Agnostic Calibration**:  
  We show that task-agnostic synthetic data often fails to reflect the structure of object detection tasks. Our method emphasizes the use of *task-specific* synthetic data, better aligning with real-world detection patterns.

- **Task-aware Synthetic Image Generation for Detection**:  
  We propose a new bounding-box sampling method that synthesizes object-centric images by reconstructing object category distributions, spatial layouts, and size priors—*without relying on any real data*.

- **Task-specific Quantized Network Distillation**:  
  We integrate task-aware fine-tuning into the quantized network distillation process, restoring detection performance while maintaining the compactness and efficiency of quantized models.

<p align="center">
  <img src="./structure.png" alt="Pipeline Structure" width="90%">
</p>


## 📁 Repository Structure

All detectors share one Python package, `dfq`, on Python 3.12 or later, managed by [uv](https://docs.astral.sh/uv/).

| Path | Content |
|------|---------|
| `src/dfq/` | The package: quantization, distillation, image generation, training, detector adapters |
| `scripts/` | One script per `dfq` command: `labels.py`, `generate.py`, `qat.py`, `ptq.py`, `evaluate.py` |
| `configs/` | One TOML config per detector and stage |
| `docs/` | [Background](docs/background.md), [user manual](docs/user-manual.md), [architecture](docs/architecture.md), [glossary](docs/glossary.md) |
| `tests/` | Unit tests that run on CPU |
| `tools/` | Dataset download |

All four detector families run on `dfq`, without MMDetection, Ultralytics or timm installed.

New to quantization or object detection? [`docs/background.md`](docs/background.md) explains the
problem, the ideas behind the method and how each command maps to them.

To start, follow the [user manual](docs/user-manual.md):

```bash
uv sync --extra cu132
uv run --no-sync dfq generate configs/resnet50/generate.toml
```

To use `dfq` in your own project, run `uv add dfq-toolkit`; the package brings the `dfq` command.
Pushing a `v*` tag releases the package to PyPI and GitHub; see the
[user manual](docs/user-manual.md#release).

## 🎀 Pretrained Model

Please refer to the [huggingface page](https://huggingface.co/papers/2507.16782) to see the pretrained model of [YOLOv5](https://huggingface.co/collections/DFQ-Dojo/yolov5-dfq-models-68a090a174a34dcb4c86c075), [YOLO11](https://huggingface.co/collections/DFQ-Dojo/yolo11-dfq-models-68a5982368c66014ff20ed3f) and [ViT](https://huggingface.co/collections/DFQ-Dojo/swin-transformer-dfq-models-68bda92e4795f9294ac3b2eb) series.

Box mAP (%) of the released checkpoints on all 5000 images of COCO val2017, measured with
`dfq evaluate`, which downloads them directly; the
[user manual](docs/user-manual.md#released-checkpoints) shows how. FP is the official float model
each checkpoint was quantized from.

| Model | FP | W8A8 | W6A6 | W4A8 |
|---|---|---|---|---|
| YOLOv5-s | 37.5 | 35.9 | 32.9 | – |
| YOLOv5-m | 45.3 | 44.0 | 41.1 | – |
| YOLOv5-l | 49.1 | 47.2 | 44.9 | – |
| YOLO11-s | 46.9 | 46.0 | –¹ | 42.6 |
| YOLO11-m | 51.6 | 49.5 | 46.4 | 46.8 |
| YOLO11-l | 53.3 | 51.2 | 47.2 | 48.3 |
| Mask R-CNN Swin-T | 46.0 | 45.3 | 42.6 | 44.1 |
| Mask R-CNN Swin-S | 48.2 | 48.0 | 45.7 | 46.9 |

¹ `DFQ-Dojo/yolo11s-dfq-lsqw6a6` holds the same file as `DFQ-Dojo/yolo11s-dfq-lsqw4a8` by mistake;
the YOLO11-s W6A6 checkpoint is lost.

Where the paper and this code differ, the code and its configs are authoritative.

## 🎈 TODO

1. Release pretrained weights of Resnet based masked rcnn models.

## 📜 License

This project includes code from [Ultralytics](https://github.com/ultralytics/ultralytics) and is therefore distributed under the **AGPL license** in compliance with their licensing terms.

## 🤝 Contribution

We welcome community contributions!  
If you find a bug or have an enhancement idea, feel free to open an issue or submit a pull request.

## 📚 Citation

If you find our work helpful, please consider citing:

```bibtex
@inproceedings{li2025task,
  title={Task-specific zero-shot quantization-aware training for object detection},
  author={Li, Changhao and Chen, Xinrui and Wang, Ji and Zhao, Kang and Chen, Jianfei},
  booktitle={2025 IEEE/CVF International Conference on Computer Vision (ICCV)},
  pages={22868--22878},
  year={2025},
  organization={IEEE}
}
```
