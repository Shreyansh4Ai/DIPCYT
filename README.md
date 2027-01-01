# DIPCYT-X40s

## Domain-Independent Scene Text Localization with Multi-Scale Polygon Transformers

DIPCYT-X40s is a complete, modular PyTorch pipeline for developing a DIPCYT-style scene-text localization system. The project combines convolutional feature extraction, partial convolution, Fourier-enhanced attention, Swin Transformer feature aggregation, and Transformer-based polygon detection heads.

The repository provides the complete software pipeline and research infrastructure. It is not presented as a fully completed or final reproduction of every experimental result from the reference paper. The implementation is intended as a strong foundation for continued model development, training, evaluation, and ablation studies.

The goal is to localize text directly as flexible polygons instead of restricting every text instance to an axis-aligned rectangle. This makes the system suitable for difficult visual conditions such as rotated text, curved text, small text, cluttered backgrounds, occlusion, and low-contrast scenes.

The repository includes:

- A modular model implementation
- COCO-Text v2 data loading and preprocessing
- Polygon-aware data augmentation
- Multi-scale Hungarian matching
- Composite polygon losses
- Mixed-precision training
- Automatic GPU memory probing
- Checkpointing and resume support
- Multi-GPU training and a self-contained Kaggle notebook
- Optuna hyperparameter optimization
- Polygon IoU and area-overlap evaluation
- A unified command-line interface
- An original experimental notebook

---

## Why Polygon-Based Text Localization?

Text in natural images is rarely perfectly horizontal or rectangular. A word may be:

- Rotated by an arbitrary angle
- Curved along an object or sign
- Perspective-distorted
- Partially occluded
- Very small compared with the image
- Embedded in a visually complex background

Rectangular detection can include a large amount of background around such text. Polygon localization provides a more expressive representation by predicting points along the text boundary.

DIPCYT-X40s represents each scene-text instance with six contour points. The points are normalized to the image coordinate system and predicted by Transformer detection heads at multiple spatial resolutions.

---

## Core Contributions

### 1. Multi-scale polygon detection

The model uses four detection heads operating at strides 8, 16, 32, and 64. Each head selects its Transformer queries from the best-scoring feature cells and predicts:

- Text confidence
- Six polygon vertices
- Reference centers used during matching

The multi-scale design allows the system to handle text instances with different sizes in the same image.

### 2. Partial convolution feature extraction

Partial convolution replaces the first two downsampling convolutions of the YOLOv5s backbone. The layer uses valid-region information while extracting features, making it well suited to scenes containing:

- Occlusion
- Missing visual information
- Degraded regions
- Low-quality imagery

### 3. Fourier-enhanced attention

The FPCBAM implementation uses Fourier features to emphasize high-frequency information such as:

- Character strokes
- Text boundaries
- Fine edge structure
- Small text details

The Fourier path is combined with channel attention, spatial attention, optional position attention, and a gated residual connection.

### 4. Transformer-based contextual reasoning

Transformer blocks are used in both the backbone and feature pyramid:

- C3TR blocks capture long-range feature relationships.
- Swin Transformer windows provide efficient local self-attention.
- Transformer polygon heads convert multi-scale features into detections.

### 5. Production-oriented training

The training system is designed for reliable, long-running experiments. It includes:

- Automatic VRAM probing
- Safe micro-batch sizing
- Mixed-precision training
- Gradient scaling
- Gradient clipping
- Multi-GPU training with DistributedDataParallel
- Automatic resume and an optional time budget
- Validation logging

---

## Model Architecture

```text
Input image
  640 x 640 RGB image
        |
        v
TPH-YOLOv5++-style backbone
  Focus
  Partial convolution
  CSP bottlenecks
  SPPF
  C3TR transformer blocks
        |
        v
FPCBAM-enhanced PANet/FPN
  Multi-scale lateral fusion
  Fourier features
  Channel attention
  Spatial attention
  Optional position attention
  Swin Transformer windows
        |
        v
Four Transformer polygon heads
  Two-dimensional positional encoding
  Transformer encoder
  Query selection from the best-scoring cells
  Transformer decoder with local feature sampling
  Layer-by-layer polygon refinement
  Text confidence prediction
        |
        v
Polygon detections
  Six vertices per text instance
  Confidence score per query
```

### Architecture flow

1. The input image is resized and normalized.
2. The backbone extracts hierarchical visual features.
3. Partial convolution improves feature extraction in incomplete or difficult regions.
4. C3TR blocks add long-range contextual reasoning.
5. PANet/FPN combines features from multiple resolutions.
6. FPCBAM emphasizes informative channels, positions, and high-frequency details.
7. Swin Transformer blocks model local spatial relationships efficiently.
8. Four polygon heads predict text instances at different scales.
9. Hungarian matching associates predictions with ground-truth polygons during training.

---

## Backbone

The backbone is implemented in `pipeline/model.py` and is the YOLOv5s backbone with partial convolution and an added Transformer block. All YOLOv5s layers (0-9) load their pretrained COCO weights, including BatchNorm statistics, which stay frozen. Only C3TR starts from random weights. Outputs have strides 8, 16, and 32.

### Focus layer

The Focus layer performs space-to-depth rearrangement. It reduces spatial resolution while increasing the channel representation, allowing the network to process local neighborhoods efficiently. With the 3 x 3 convolution that follows, it is mathematically equivalent to the 6 x 6 stem of YOLOv5 v6+, so the pretrained stem weights are rearranged and loaded exactly.

### Partial convolution blocks

Each partial convolution block:

1. Receives image features and an optional validity mask.
2. Computes a convolution over valid feature regions.
3. Rescales the response by `sum(1) / sum(M)`, as in Eq. 1 of the paper.
4. Applies normalization and SiLU activation.

When no explicit mask is supplied, the implementation uses an all-valid mask, so the layer remains compatible with ordinary image inputs.

### CSP feature blocks

CSP bottlenecks split the feature stream into transformed and shortcut paths. The two paths are then concatenated and projected. This preserves efficient feature reuse while increasing representational depth.

### SPPF

The SPPF module uses repeated max pooling to provide multiple receptive-field sizes. It helps the network combine local text information with broader scene context.

### C3TR

C3TR adds Transformer encoder layers after SPPF:

1. Spatial features are converted into tokens.
2. Multi-head self-attention models relationships between locations.
3. Feed-forward layers transform the token features.
4. The tokens are restored to a spatial feature map.
5. Transformer and convolutional paths are fused.
6. The result is added to the input through a small learnable scale, so pretrained features are almost unchanged at the start of training.

---

## FPCBAM Attention

FPCBAM is implemented as a Fourier-augmented attention module.

### Fourier branch

The Fourier branch:

1. Converts features to a stable floating-point representation.
2. Computes a two-dimensional FFT.
3. Removes the DC component.
4. Applies the inverse FFT.
5. Combines the high-frequency result with the original feature.

This exposes high-frequency structure that can help distinguish text strokes and boundaries from smooth backgrounds.

### Channel attention

Channel attention uses both global average pooling and global maximum pooling. The pooled descriptors pass through a lightweight MLP to generate learned channel gates.

### Spatial attention

Spatial attention combines channel-wise mean and maximum maps. A dilated convolution then produces a spatial attention mask that highlights useful image locations.

### Position attention

The optional position-attention module models pairwise relationships between spatial locations. It is selectively enabled by configuration to balance contextual modeling and memory usage.

### Gated residual fusion

FPCBAM uses a learnable residual gate initialized at zero. This starts the module close to an identity mapping and allows the attention contribution to grow smoothly during training.

---

## PANet and Swin Transformer Feature Pyramid

The feature pyramid combines top-down and bottom-up paths:

- Top-down fusion transfers semantic information to higher-resolution features.
- Bottom-up aggregation strengthens localization information.
- Lateral projections align channel dimensions.
- FPCBAM modules refine the fused features.
- Swin blocks provide local self-attention.

### Swin windows

The Swin implementation uses:

- Local attention windows
- Relative positional biases
- Regular windows
- Shifted windows
- Layer normalization
- MLP transformations

Regular and shifted windows allow neighboring regions to exchange information without requiring full global attention at every layer.

---

## Transformer Polygon Heads

Each detection head is a DETR-style Transformer module. The default configuration uses:

```text
Detection heads: 4 (strides 8, 16, 32, 64)
Queries per head: 64
Total queries: 256
Polygon points: 6
Encoder layers per head: 0, 1, 2, 2
Decoder layers: 3
Attention heads: 8
Feed-forward dimension: 1024
```

### Two-dimensional positional encoding

The feature map receives sinusoidal positional information before entering the Transformer encoder. This preserves the spatial meaning of each token.

### Query selection

Every feature cell scores itself as text and proposes a polygon. The best-scoring cells become the decoder queries, so each query starts close to a possible text instance.

### Polygon refinement

Each decoder layer combines global cross-attention with features sampled at the vertices and center of the current polygon, then predicts a correction in logit space:

```text
refined polygon = sigmoid(logit(current polygon) + predicted offset)
```

Global attention alone left queries a few pixels off target, which is enough to miss IoU 0.5 on small words.

### Confidence prediction

The confidence head predicts whether each query corresponds to text. The initial confidence bias is negative, so the model begins with conservative predictions.

### Differences from the paper

Query selection and local feature sampling are additions of this project; the paper does not describe them. The paper also does not specify how the partial-convolution mask is obtained, so an all-valid mask is used.

---

## Data Pipeline

The data pipeline is implemented in `pipeline/dataset.py`.

The default dataset is COCO-Text v2 paired with COCO 2014 images.

### Annotation processing

The loader:

- Reads COCO-Text annotations.
- Uses legible text of at least 8 pixels (at 640 x 640) as training targets.
- Marks illegible, smaller, or mostly cropped-out text as ignore regions, which are neither rewarded nor penalized.
- Builds a compact annotation cache.
- Loads polygons or masks when available.
- Falls back to bounding boxes when polygon data is unavailable.
- Converts annotations to six-point contours.
- Normalizes coordinates to `[0, 1]`.

### Polygon canonicalization

Equivalent polygons can have different point orderings. To make matching and coordinate loss more stable, the implementation:

- Enforces a consistent winding direction.
- Selects a deterministic starting vertex.
- Rotates the contour sequence into canonical order.

### Six-point conversion

Annotations are converted to a fixed vertex order: top-left, top-middle, top-right, bottom-right, bottom-middle, bottom-left. The corners are always preserved, because uniform resampling along the perimeter would cut them off and shrink the ground truth.

### Batch collation

Images can contain different numbers of text instances. The data loader:

- Pads target polygons to a configured maximum.
- Creates a boolean valid-target mask.
- Excludes padded targets from loss and evaluation.

### Preprocessing

The default image preprocessing is:

```text
Input resolution: 640 x 640
Color format: RGB
Interpolation: bilinear
Normalization: ImageNet mean and standard deviation
```

The model converts its input back to the `[0, 1]` range that the pretrained YOLOv5s backbone expects. An unreadable image raises an error instead of being replaced by a black frame.

### Augmentation

The training pipeline supports:

- Horizontal flipping
- Random scaling and cropping
- Rotation
- HSV color jitter
- Gaussian blur

Default values:

```text
Scale range: 0.5 to 2.0
Horizontal flip probability: 0.5
Rotation range: +/-10 degrees
Color jitter probability: 0.5
Gaussian blur probability: 0.2
Rotation probability: 0.4
```

---

## Hungarian Matching and Loss

The training objective is implemented in `pipeline/losses.py`.

The composite loss is:

```text
L = lambda_coord * L_coord
  + lambda_giou * L_giou
  + lambda_conf * L_focal
  + lambda_shape * L_shape
```

### Coordinate loss

The coordinate term measures the absolute difference between matched predicted and ground-truth polygon points.

### GIoU loss

The GIoU term uses polygon-derived bounding boxes to provide a spatial-overlap signal in addition to point-wise coordinate supervision.

### Focal confidence loss

The focal confidence term handles the imbalance between positive text queries and the much larger number of negative queries. It is normalized by the number of matched text instances, and queries inside ignore regions are excluded.

### Shape regularization

The shape term is a differentiable convexity penalty that discourages self-intersecting polygons.

### Deep supervision

The same loss is applied to every decoder layer and to the per-cell proposals.

### Multi-scale matching

Ground-truth polygons are assigned to a detection scale using normalized size buckets:

```text
0.08
0.16
0.30
```

The Hungarian assignment cost combines:

- Classification cost
- Center distance
- Size difference
- GIoU cost

This creates an explicit one-to-one relationship between text instances and prediction queries.

---

## Training System

The training loop is implemented in `pipeline/train.py`.

### Mixed precision

CUDA autocasting and gradient scaling reduce memory usage and improve training throughput while preserving stable optimization.

### VRAM-aware batch sizing

Before training, the system can probe feasible batch sizes and select a safe micro-batch for the available GPU memory.

### Gradient accumulation

Gradient accumulation allows the project to reach a larger effective batch size even when the GPU cannot fit a large micro-batch.

### Backbone scheduling

The pretrained backbone trains with 0.1 times the base learning rate. It can also be frozen for the first epochs with `backbone_unfreeze_epoch`. The schedule is a linear warm-up followed by cosine decay.

### Multi-GPU training

Launching with `torchrun` enables DistributedDataParallel. The batch size in the configuration is per GPU.

### Checkpointing

Every run writes to the checkpoint directory:

| File | Contents |
|---|---|
| `last.pth` | Full training state (model, optimizer, scheduler, AMP scaler, epoch), used to resume |
| `best_model.pth` | Weights with the highest validation F1, and their confidence threshold |
| `history.csv` | Loss and validation metrics per epoch |

`--resume auto` continues from `last.pth`. Setting `max_hours` stops training cleanly between epochs before a session limit. The number of epochs, the batch size, and the number of GPUs must stay the same when resuming, because the learning-rate schedule depends on them; a mismatch raises an error.

### Logging

The logger records:

- Epoch progress
- Training loss
- Learning rate
- GPU memory usage
- Validation metrics
- Area-overlap metrics

---

## Hyperparameter Optimization

Hyperparameter search is implemented in `pipeline/optuna_search.py`.

The search uses:

- Optuna TPE sampling
- Hyperband pruning
- Fixed random seeds
- VRAM-feasible batch-size options
- Proxy training for rapid experimentation

The search space includes:

- Optimizer
- Learning rate
- Weight decay
- Scheduler
- Warmup steps
- Batch size
- Focal-loss parameters
- GIoU and shape-loss weights
- Hungarian matching costs
- FPCBAM reduction ratio
- Backbone unfreeze epoch

The exported configuration is stored in:

```text
optuna_results/best_params.yaml
```

`production_config.yaml` and `extended_config.yaml` hold parameters found with an earlier version of the pipeline. That version had errors that made the search results unreliable, so these files are kept only for reference. Use `default_config.yaml` or `kaggle_config.yaml`.

---

## Evaluation

Evaluation is implemented in `pipeline/eval.py`.

### Polygon IoU

The evaluator uses Shapely with:

- Axis-aligned bounding-box pre-filtering
- Invalid-polygon repair
- Convex-hull fallback
- Degenerate-polygon protection

### Instance metrics

Predictions are greedily matched to ground truth using polygon IoU. The evaluator reports:

- Precision
- Recall
- F1
- True positives
- False positives
- False negatives

Predictions inside ignore regions are not counted as false positives.

### Raster area-overlap metrics

The project also computes pixel-area metrics:

```text
Area precision = intersection area / predicted area
Area recall    = intersection area / ground-truth area
Area F1        = harmonic mean of area precision and area recall
```

### Confidence threshold sweep

The sweep command evaluates multiple confidence thresholds and identifies the strongest operating point for F1. During training the threshold is chosen on the validation split; the Kaggle notebook then reuses it on the test split.

---

## Dataset Setup

Download or prepare the COCO-Text v2 annotations and COCO 2014 images, then place them in the project directory:

```text
train2014/
cocotext.v2.json
```

The annotation loader automatically creates:

```text
cocotext_compact_v2.pkl
```

Large datasets, checkpoints, and generated outputs are excluded from Git tracking through `.gitignore`.

---

## Installation

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
```

### Windows PowerShell

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Linux or macOS

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

For GPU training, install the PyTorch build that matches your CUDA environment using the official PyTorch installation instructions.

---

## Usage

### Train on Kaggle

`kaggle_train.ipynb` is self-contained and does not need this repository to be cloned.

1. Upload the notebook to Kaggle.
2. Select the **GPU T4 x2** accelerator and turn Internet on.
3. Add the `sauravchat/mscoco2014` dataset as input.
4. Choose **Save Version**, then **Save & Run All**.

The first session also checks that the model can memorize eight images before it starts training.

#### Training in several sessions

Kaggle stops a session after 12 hours, so the 60 epochs are split over several sessions. The notebook plans for 11.5 hours in total: training stops between epochs, and the last checkpoint is saved with the output.

For every later session:

1. Add the output of the previous version as an input. If it is already attached, update it to the newest version.
2. Set `CONTINUE_FROM_EPOCH` in the first code cell to the number printed at the end of the previous session.
3. Choose **Save & Run All** again.

The notebook stops within minutes if the checkpoint is missing or outdated. The log shows the training time left after each epoch. To use only part of the weekly GPU quota, lower `SESSION_HOURS`. The test split is scored once, after the last epoch.

`kaggle_train_v2.ipynb` trains version 2 in the same way. Its first session also needs the baseline's `best_model.pth` as an input. It is generated from `pipeline/` and `kaggle_config_v2.yaml`; after changing either, rebuild it with:

```bash
python make_kaggle_notebook.py
```

### Train the model

```bash
python run.py train --config default_config.yaml
```

With several GPUs on Linux:

```bash
torchrun --standalone --nproc_per_node=2 -m pipeline.train --config default_config.yaml
```

### Resume training

```bash
python run.py train --config default_config.yaml --resume auto
```

### Evaluate a checkpoint

```bash
python run.py eval \
  --checkpoint checkpoints/best_model.pth \
  --config default_config.yaml \
  --split val
```

### Find the best confidence threshold

```bash
python run.py sweep \
  --checkpoint checkpoints/best_model.pth \
  --config default_config.yaml \
  --split val
```

### Run Optuna search

```bash
python run.py optuna \
  --config default_config.yaml \
  --n-trials 30 \
  --pruner hyperband \
  --out-dir optuna_results
```

---

## Project Structure

```text
.
├── pipeline/
│   ├── model.py
│   ├── dataset.py
│   ├── losses.py
│   ├── eval.py
│   ├── train.py
│   ├── config.py
│   ├── pretrained.py
│   └── optuna_search.py
├── run.py
├── kaggle_train.ipynb
├── kaggle_config.yaml
├── kaggle_train_v2.ipynb
├── kaggle_config_v2.yaml
├── make_kaggle_notebook.py
├── default_config.yaml
├── production_config.yaml
├── extended_config.yaml
├── build_production_config.py
├── export_study.py
├── run_optuna.py
├── run_progressive_test.py
├── inspect_sample_blocks.py
├── test_loader_step.py
├── coco-dipcyt-x40s (1).ipynb
├── requirements.txt
└── .gitignore
```

### Important modules

| Module | Responsibility |
|---|---|
| `pipeline/model.py` | Backbone, FPCBAM, PANet, Swin blocks, polygon heads |
| `pipeline/dataset.py` | Annotation loading, polygon processing, augmentation, loaders |
| `pipeline/losses.py` | Hungarian assignment and composite polygon loss |
| `pipeline/train.py` | Single- and multi-GPU training, AMP, checkpoints, logging |
| `pipeline/eval.py` | Polygon IoU, instance metrics, raster metrics |
| `pipeline/config.py` | Typed configuration dataclasses and YAML serialization |
| `pipeline/pretrained.py` | YOLOv5 backbone weight loading |
| `pipeline/optuna_search.py` | Optuna sampler, pruner, and parameter export |
| `run.py` | Unified training, evaluation, sweep, and HPO CLI |

---

## Implementation Status

This repository contains a complete and runnable software pipeline for the DIPCYT-X40s project:

- Model construction
- Dataset loading
- Polygon preprocessing
- Data augmentation
- Multi-scale matching
- Loss computation
- Training
- Checkpointing
- Evaluation
- Confidence-threshold sweeps
- Hyperparameter search

### Results on COCO-Text

Baseline model (YOLOv5s backbone, 640 px, 60 epochs, `kaggle_train.ipynb`), with the confidence threshold chosen on validation:

| Split | Precision | Recall | F1 (IoU 0.5) | Pixel-area F1 |
|---|---|---|---|---|
| Validation (2,184 images) | 0.697 | 0.589 | 0.638 | 0.707 |
| Test (1,077 images) | 0.721 | 0.610 | 0.661 | 0.725 |

The paper reports a pixel-area F1 of 0.92 on COCO-Text. It does not state the training settings or which images form its test split, so the two numbers are not measured on the same images.

### Version 2

Error analysis of the baseline showed three weaknesses: correct polygons with low confidence, loosely fitting polygons, and missed words under 10 pixels tall. Version 2 (`kaggle_config_v2.yaml`, `kaggle_train_v2.ipynb`) addresses them:

| Change | Setting |
|---|---|
| The score is trained to predict the IoU of its polygon (varifocal loss) | `loss.quality_scores` |
| Text near a size threshold is taught to both neighboring heads; duplicates are removed at inference | `matcher.bucket_overlap` |
| Validation and `best_model.pth` use averaged weights (EMA) | `train.ema_decay` |
| Larger backbone: YOLOv5 s, m, or l | `model.backbone_variant` |
| 768 px input (must be a multiple of 64) | `model.img_size`, `data.img_size` |
| Training starts from the baseline's weights wherever shapes match | `train.init_from` |

Version 2 has not been trained in full yet. Tests so far:

- **Loss changes:** heads fine-tuned for 400 steps from the baseline and scored on 700 validation images. F1 went from 0.633 (control) to 0.636 with shared size ranges and 0.639 with quality-aware scores as well. The combined gain of 0.005 is within noise (95% interval -0.002 to +0.012).
- **Resolution:** the baseline, without retraining, goes from 0.653 to 0.661 F1 on 300 validation images when evaluated at 768 px.
- **Cost:** 1.28 times the training time per image of the baseline, and 1.5 times the memory.
- **Mechanics:** initialization from the baseline, stopping, resuming with averaged weights, and evaluation were tested on a small subset with one GPU.

The research implementation is still under active development. The repository should therefore be understood as a complete pipeline and implementation foundation, not as a claim that the original paper has been fully reproduced or that all final experiments have been completed.

Training outputs, checkpoints, logs, datasets, and generated experiment artifacts are intentionally kept outside the public source tree and are excluded by `.gitignore`.

---

## Reproducibility

The implementation exposes model, data, loss, matcher, hardware, and training settings through YAML configuration files.

Reproducibility features include:

- Fixed random seed
- Deterministic dataset splitting
- Explicit augmentation parameters
- Explicit optimizer and scheduler settings
- Saved model checkpoints
- Persistent training logs
- Exported hyperparameter configurations
- Configurable hardware behavior

The main configuration files are:

```text
default_config.yaml      local training
kaggle_config.yaml       Kaggle training, baseline
kaggle_config_v2.yaml    Kaggle training, version 2
```

---

## Research Reference

This project is inspired by:

> Ayush Roy, Shivakumara Palaiahnakote, Umapada Pal, and Cheng-Lin Liu,  
> **A Novel Domain Independent Scene Text Localizer**, Pattern Recognition, 2024.

The implementation is intended for research, experimentation, and educational use.

---

## License

Add the license appropriate for your intended use before distributing the repository.
