# Background: what this project does and why

This page is for readers who know deep learning (training with backpropagation, CNNs, maybe
transformers) but not quantization or object detection. It explains the problem, the ideas the
method builds on, and how each script maps to them. The [user manual](user-manual.md) then shows
how to run things, and the [architecture](architecture.md) shows how the code is organised. Short
definitions of every term are in the [glossary](glossary.md).

## The problem in one paragraph

A trained detector stores its weights and computes its activations in 32-bit floats. On phones,
cameras and accelerators, 8-bit or 4-bit integers are much cheaper: less memory, less bandwidth,
faster arithmetic. Rounding a trained network to so few bits hurts its accuracy, and the usual
cure is to fine-tune it with the rounding in place. That fine-tuning needs training images, which
are often unavailable: they may be private, licensed or simply too large to ship. This project
quantizes object detectors **without their training images**. It first generates images from the
trained detector itself, then fine-tunes the low-bit detector on those images while it imitates
the original one.

## Object detection

An object detector takes an image and returns a list of **boxes**, each with a **class** (such as
"person" or "car") and a **confidence score**. A box is written `[x1, y1, x2, y2]`, its top-left and
bottom-right corners in pixels.

The project covers two kinds of detector:

- **YOLO** (YOLOv5 and YOLO11) is a *one-stage* detector. A CNN predicts boxes and class scores
  for a dense grid of positions in one forward pass.
- **Mask R-CNN** is a *two-stage* detector. A region proposal network (RPN) first proposes
  candidate boxes; a second head then classifies and refines each candidate and also predicts a
  pixel mask. Its **backbone**, the network that turns the image into feature maps, is either a
  CNN (ResNet-50) or a vision transformer (Swin or DeiT).

A detector predicts many overlapping boxes for the same object. **Non-maximum suppression (NMS)**
keeps the highest-scoring box and removes boxes that overlap it too much. Overlap is measured by
**intersection over union (IoU)**: the area two boxes share divided by the area they cover
together, from 0 (disjoint) to 1 (identical).

Training a detector needs labels: the true boxes and classes of each image. Its loss compares the
predictions with those labels: for YOLO11, a box-regression term, a classification term and a
box-distribution term; for Mask R-CNN, terms for proposals, boxes, classes and masks. This project
reuses each detector's own loss as a building block.

### How detectors are scored

The standard benchmark is **COCO**: 118,000 training images and 5,000 validation images (val2017)
with 80 object classes. Results are reported as **mAP** (mean average precision):

1. A predicted box counts as correct if its class is right and its IoU with a true box is above a
   threshold.
2. Sorting predictions by score and sweeping the score threshold gives a precision–recall curve;
   its area is the *average precision* (AP) of one class.
3. mAP averages AP over the 80 classes. **mAP50** uses an IoU threshold of 0.5. Plain **mAP**
   (also written mAP50-95) averages over thresholds 0.50, 0.55, ..., 0.95, so it also rewards
   precise boxes.

Values are fractions or percentages: YOLO11-s scores about 47.0 mAP, Mask R-CNN with ResNet-50
about 38. A drop of one point is noticeable; a drop of ten is severe.

## Quantization

### Uniform quantization

To store a tensor in `b` bits, pick a **step size** `s` and map each value to the nearest multiple
of `s` that fits the integer range:

```text
q  = clamp(round(x / s), qn, qp)     # an integer
x' = q * s                           # the value the network computes with
```

For signed 8 bits the range is `qn = -128` to `qp = 127`. With `s = 0.1`, the value 0.37 becomes
`q = 4` and `x' = 0.4`; the value 20 becomes `q = 127` and `x' = 12.7`. The step size trades
**rounding error** (small values lose detail when `s` is large) against **clipping error** (large
values saturate when `s` is small). Fewer bits make both worse.

**WxAy** names a setting: weights in `x` bits, activations (the inputs of each layer) in `y` bits.
W8A8 is mild, W6A6 and W4A8 are hard. The paper and this project quantize each tensor with one
step size ("per-tensor") and keep the range symmetric around zero. Some layers stay in float, as is
common: for YOLO, the first convolution and the detection head; for Mask R-CNN, everything outside
the quantized part of the backbone.

### Fake quantization

Training with real integers is awkward, so QAT simulates them: in the forward pass, each quantized
layer rounds its input and its weight as above and then runs the usual float convolution or matrix
multiply. This is **fake quantization**. The network behaves exactly like its integer version but
stays a normal PyTorch module. In `dfq`, `QuantConv2d` and `QuantLinear` (in `src/dfq/quant/`) do
this.

`round` has zero gradient almost everywhere, which would stop training. The
**straight-through estimator (STE)** treats rounding as the identity in the backward pass: the
gradient passes through unchanged for values inside the range and is zero for clipped values.

### PTQ and QAT

- **Post-training quantization (PTQ)** only chooses step sizes, from a few batches of data. It is
  fast and works well at 8 bits, but loses much accuracy at lower bits. `scripts/ptq.py` runs the
  simplest form, *min-max calibration*: each step size covers the largest value seen.
- **Quantization-aware training (QAT)** fine-tunes the weights with fake quantization in place,
  so the network learns to live with the rounding. It recovers far more accuracy, but it needs
  training data and compute.

### LSQ: learning the step size

**LSQ** (learned step-size quantization, [Esser et al. 2020](https://arxiv.org/abs/1902.08153))
makes each step size `s` a trainable parameter. Its gradient comes from the same STE trick and is
scaled by `1 / sqrt(numel(x) * qp)` so that step sizes learn at a sensible speed. A step size starts
at `2 * mean(|x|) / sqrt(qp)` from the first batch it sees. **LSQ+**
([Bhalgat et al. 2020](https://arxiv.org/abs/2004.09576)) adds a learned offset, which helps for
activations that are not centred on zero. The method uses LSQ; LSQ+ is a baseline.
`src/dfq/quant/functions.py` gives the exact forward and backward rules.

## Quantization without data

### Why data is the obstacle

QAT needs images that look like the training set. **Zero-shot quantization** (also *data-free*
quantization) assumes none are available: only the trained float model is. The common answer is to
generate a **calibration set**, synthetic images that the float model "recognises", and to run QAT
on them.

### Model inversion

**Model inversion** generates images by optimizing the pixels instead of the weights. Start from
noise, freeze the network, and run gradient descent on the input so that some loss of the
network's outputs goes down. With only that loss the images become adversarial noise, so
**priors** keep them natural:

- **Batch-norm statistics prior** ([DeepInversion](https://arxiv.org/abs/1912.08795)). Each
  batch-norm layer stores the running mean and variance of its input over the training set. The
  prior asks the generated batch to reproduce those statistics at every layer, which makes its
  features resemble real images. This is the strongest signal; it is why BN layers matter here.
- **Total variation (TV)** penalizes differences between neighbouring pixels, which removes
  high-frequency noise.
- **Patch similarity entropy** ([PSAQ-ViT](https://arxiv.org/abs/2203.02250)) plays a similar role
  for vision transformers, which have no batch norm in their attention blocks.

### Task-specific generation

Earlier zero-shot methods targeted classifiers: they asked the generated image to be classified as
a chosen class. A detector needs more: objects of given classes **at given places and sizes**,
several per image. The paper's key idea is to make generation *task-specific*: choose target boxes
first, then optimize the image so that the detector's own training loss on those boxes is low. The
detector then "sees" the requested objects where they were requested. `src/dfq/synthesis/` does
this; its objective is

```text
detection loss on the target boxes
+ TV prior + batch-norm statistics prior (+ attention entropy for transformers)
```

computed on a randomly augmented copy of the images, optimized with Adam: 2,500 steps for
YOLOv5s, 3,000 for YOLO11s, 2,000 for Swin and 300 for ResNet-50.

### Where the boxes come from

- **Real labels** (the paper's main results): the boxes and classes of COCO training images,
  *without the images*: 2,048 images' worth for YOLO and Swin, 500 for ResNet-50. Labels are much
  less sensitive than photos, and the paper argues they are a realistic thing to have.
- **Adaptive label sampling** (the paper's fully data-free variant): start with one random box per
  image. During generation, a **verifier** (usually the float detector) looks at the images; each
  confident new detection becomes an additional box, and boxes it cannot find are dropped. The
  label set grows into plausible multi-object layouts.

## Fine-tuning with distillation

With a calibration set in hand, Stage II runs QAT. Generated images are few and imperfect, so plain
QAT on their labels alone would overfit. Instead the quantized network (the **student**) also
imitates the float network (the **teacher**), which is **knowledge distillation**
([Hinton et al. 2015](https://arxiv.org/abs/1503.02531)). The loss has three weighted terms:

| Term | What it compares | Why |
|---|---|---|
| Detection | The student's predictions with the boxes of the generated images | Keeps the task in view; the paper calls this task-specific distillation |
| Logit | The outputs of one layer (the YOLO head, or the Mask R-CNN RPN), as KL divergence of temperature-softened distributions | Transfers the teacher's full output, not just the top box |
| Feature | The outputs of chosen intermediate layers (for YOLO, every convolution and batch norm), by mean squared error | Aligns intermediate representations layer by layer |

The teacher is frozen. The student starts from the teacher's weights, so QAT only has to recover
what rounding destroyed. Training runs on the generated images (100 epochs for YOLO and ResNet-50,
15 for Swin), scores the student on COCO val2017 and keeps the best epoch.

## The pipeline, script by script

```text
COCO train labels ──► labels.py ──► label set (boxes only, no images)
                                        │
          float detector ──► generate.py ──► calibration set (synthetic images + boxes)
                                        │
 float teacher + quantized student ──► qat.py ──► quantized checkpoint
                                        │
                 COCO val2017 ──► evaluate.py ──► mAP
```

| Stage | Script | Config | Writes |
|---|---|---|---|
| Labels | `scripts/labels.py` | `configs/labels/*.toml` | a label set (`.jsonl`) |
| Stage I: generation | `scripts/generate.py` | `configs/<family>/generate.toml` | a synthetic set directory |
| Stage II: QAT | `scripts/qat.py` | `configs/<family>/qat_ours.toml` | `best.pt`, `last.pt`, `epochs.jsonl` |
| Evaluation | `scripts/evaluate.py` | `configs/<family>/evaluate.toml` | box (and mask) mAP |

Generation is the expensive stage: every batch of images needs thousands of forward and backward
passes through the detector, so 2,048 images take many GPU-hours. A QAT epoch is cheap by
comparison; scoring the student on val2017 takes a large share of QAT's time. The `qat_real_*`
configs train the same student on real COCO images instead, as the paper's LSQ baselines do.

## Reading the numbers

The README lists the box mAP of the released checkpoints next to their float models. Two
comparisons matter:

- **Quantized vs float.** The gap is what quantization costs. For YOLO11-s it is about 1 point at
  W8A8 and about 4 points at W4A8.
- **Zero-shot vs real-data QAT.** The paper compares with LSQ trained on all of COCO or on 2,000
  real images. Reaching the full-data number without any real image is the goal.

## Further reading

| Topic | Source |
|---|---|
| This method | Li et al., *Task-Specific Zero-shot Quantization-Aware Training for Object Detection*, ICCV 2025 ([arXiv 2507.16782](https://arxiv.org/abs/2507.16782)) |
| A survey of quantization | Gholami et al., *A Survey of Quantization Methods for Efficient Neural Network Inference* ([arXiv 2103.13630](https://arxiv.org/abs/2103.13630)) |
| LSQ, LSQ+ | [arXiv 1902.08153](https://arxiv.org/abs/1902.08153), [arXiv 2004.09576](https://arxiv.org/abs/2004.09576) |
| Model inversion with BN statistics | DeepInversion, [arXiv 1912.08795](https://arxiv.org/abs/1912.08795) |
| Zero-shot quantization for classifiers | ZeroQ, [arXiv 2001.00281](https://arxiv.org/abs/2001.00281); PSAQ-ViT, [arXiv 2203.02250](https://arxiv.org/abs/2203.02250) |
| Knowledge distillation | Hinton et al., [arXiv 1503.02531](https://arxiv.org/abs/1503.02531) |
| Detectors | Mask R-CNN, [arXiv 1703.06870](https://arxiv.org/abs/1703.06870); Swin Transformer, [arXiv 2103.14030](https://arxiv.org/abs/2103.14030); [Ultralytics YOLO docs](https://docs.ultralytics.com) |
| COCO and mAP | [COCO detection evaluation](https://cocodataset.org/#detection-eval) |
