# Glossary

| Term | Meaning |
|---|---|
| **Adapter** | A class in `src/dfq/models/` that makes one detector family satisfy the `Detector` protocol |
| **Adaptive label sampling** | The paper's way to make labels without real data: start from one random box per image and let box sampling grow the set |
| **AMP** | Automatic mixed precision: running parts of training in 16-bit floats |
| **Backbone** | The part of a detector that turns the image into feature maps, such as ResNet-50 or Swin |
| **BN prior** | A generation loss that compares each batch-norm layer's input statistics with its running statistics |
| **Box sampling** | During generation, replacing boxes with the verifier's confident, new detections |
| **Calibration set** | The images that quantization-aware training uses; here, generated images |
| **CI** | Continuous integration: GitHub runs the checks on every pull request and push to `main` |
| **COCO** | Common Objects in Context, the detection dataset with 80 object classes |
| **Cutout** | An augmentation that blanks random rectangles of an image; the `erase` option in generation |
| **DIST** | A distillation loss that matches inter- and intra-class relations ([paper](https://arxiv.org/abs/2205.10536)) |
| **Distillation (KD)** | Training a student to match a teacher's outputs as well as the labels |
| **EMA** | Exponential moving average of the weights, which YOLO training evaluates |
| **Fake quantization** | Rounding a layer's input and weight to the integer grid in the forward pass, then computing in float, so a float network behaves like its integer version |
| **Family** | A detector architecture with its weights, such as `resnet50` |
| **IoU** | Intersection over union: the area two boxes share divided by the area they cover together |
| **KL divergence** | A distance between two probability distributions, used as the logit distillation loss |
| **Label set** | A JSON Lines file of boxes, normalized to `[0, 1]`, that generation starts from |
| **Letterbox** | Resizing an image to fit a square without changing its ratio, and padding the rest with grey |
| **LSQ, LSQ+** | Learned step-size quantization, without and with a learned offset |
| **mAP** | Mean average precision, COCO's detection score; `mAP50` counts a box as correct at IoU 0.5 |
| **Min-max calibration** | The PTQ that `dfq ptq` runs: each step size is the largest magnitude seen on a few images, divided by the largest integer |
| **Model inversion** | Generating inputs by optimizing pixels, with the network frozen, so that a loss of its outputs goes down |
| **NMS** | Non-maximum suppression: keeping the best of several overlapping predicted boxes |
| **One-stage, two-stage** | A one-stage detector (YOLO) predicts boxes in one pass; a two-stage detector (Mask R-CNN) proposes regions, then classifies and refines them |
| **Prior** | A generation loss that keeps images realistic, such as total variation |
| **PTQ** | Post-training quantization: choosing step sizes from a little data, without training the weights |
| **QAT** | Quantization-aware training: training a model whose layers simulate low-bit arithmetic |
| **Real labels** | The boxes and classes of COCO train2017, without its images; the label set of the paper's main results |
| **Recipe** | A function in `src/dfq/recipes/` that runs one stage from one config record |
| **Released checkpoint** | A quantized model the authors published on Hugging Face under `DFQ-Dojo/`, written by the old code; `evaluate.py` loads it by name through `released` |
| **RPN** | Region proposal network: the Mask R-CNN head whose outputs the logit distillation matches |
| **Safetensors** | A file format that stores named tensors after a JSON header, used by Hugging Face |
| **Scope** | The layers a model quantizes, named by patterns over module names |
| **STE** | Straight-through estimator: treating rounding as the identity in the backward pass so gradients can flow |
| **Step size** | The distance between neighbouring quantized values; LSQ learns it |
| **Synthetic set** | A directory of generated images, their boxes and a manifest |
| **Teacher, student** | The full-precision detector, and its quantized copy that learns from it |
| **Trusted publishing** | PyPI accepts an upload from a named GitHub workflow without a stored token |
| **TV** | Total variation: the summed difference between neighbouring pixels |
| **Verifier** | The detector that scores generated images to keep the best and to sample boxes |
| **WxAy** | Weights in x bits and activations in y bits, such as W4A8 |
| **Zero-shot quantization** | Quantizing a model without any of its training images; also called data-free quantization |
