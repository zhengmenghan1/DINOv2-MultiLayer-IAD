# DINOv2-MultiLayer-IAD: Unsupervised Industrial Anomaly Detection and Localization with Frozen Multi-Layer DINOv2 Features and Memory Bank

**English** | [简体中文](README_zh.md) | [Русский](README_ru.md)

An unsupervised industrial defect detection and pixel-level localization framework built on frozen pre-trained **DINOv2** multi-layer patch features and a normal-sample **Memory Bank**. Designed for the 30-class **Omni-AD (CVPR 2026)** industrial inspection benchmark, it balances localization accuracy, low-latency inference, and strict unsupervised compliance constraints.

> **Data Notice**: This repository releases algorithm source code and configuration files only. It does **not** contain any training images, test images, ground-truth pixel masks (GT masks), or private external data. Please obtain the dataset independently in accordance with its official terms.

---

## Demo

<p align="center">
  <img src="assets/promo.gif" alt="DINOv2-MultiLayer-IAD Demo" width="100%" />
</p>

---

## Key Features

- **Strictly Unsupervised & Fully Frozen Inference**: Training uses only normal samples (`train/good`) to extract features and build the memory bank without updating backbone parameters. During inference, the model runs strictly under `eval()` + `inference_mode()` with a read-only memory bank, eliminating any Test-Time Adaptation (see [COMPLIANCE.md](COMPLIANCE.md)).
- **Multi-Layer DINOv2 Feature Fusion**: Adopts frozen DINOv2 + Register backbones (`vit_small_patch14_reg4_dinov2.lvd142m` / `vit_base_patch14_reg4_dinov2.lvd142m`), extracts patch features from Transformer blocks `[2, 5, 8, 11]`, applies per-layer L2 normalization, and concatenates them.
- **Decoupled Image-Level and Pixel-Level Post-Processing**:
  - Selectively applies per-class **Center-Surround Sharpening** to pixel anomaly maps (suppressing background drift to boost AUPRO / F1) or **Peak-Preserving Upsampling** (preventing tiny defects from being diluted during interpolation);
  - Computes image-level anomaly scores over unsharpened score maps with per-class aggregation strategies (`max` / `mean` / `top1%` / `q99.9`);
  - Supports threshold binarization, morphological filtering, and polygon contour export in original image coordinates (defect-free images uniformly output `[]`).
- **Low-Latency 3-Stage Asynchronous Inference Pipeline**: `Multi-threaded CPU decoding & resizing ∥ Main-thread GPU FP16 forward pass & nearest-neighbor retrieval ∥ Background-thread polygon extraction & artifact serialization`, reusing backbone instances across categories with matching configurations.
- **OOM-Free Streaming Evaluation for High-Resolution Images**: Provides histogram-based streaming pixel-level AUROC / AP / F1 and AUPRO evaluation modules.

---

## Directory Structure

```text
.
├── configs/
│   ├── per_class.yaml          # Final 30-class configs (backbone, resolution, thresholds, smoothing & post-processing)
│   ├── per_class_uniform.yaml  # Uniform baseline configuration
│   ├── base.yaml               # General project configuration template
│   └── size_to_class.json      # Auxiliary mapping from native image resolution to category name
├── src/
│   ├── models/featbank/
│   │   ├── vit.py              # Frozen DINOv2 feature extraction and PatchBank nearest-neighbor retrieval
│   │   ├── model.py            # ResNet baseline implementation
│   │   ├── normalstats.py      # Optional: normal-only diagonal positional residual gating
│   │   └── pixel_fusion.py     # Optional: pixel anomaly map fusion
│   ├── datasets/omni_ad.py     # Dataset indexing and data loaders
│   ├── metrics/                # Image/pixel-level evaluation and streaming AUPRO
│   ├── platform/               # Result JSON, pred.json/.npy, and training/inference loggers
│   ├── postprocess.py          # Anomaly map to polygon contour conversion
│   ├── compliance.py           # Runtime guards for frozen inference and read-only memory banks
│   └── image_io.py             # Image reader compatible with Unicode/non-ASCII file paths
├── tools/
│   └── run_inference.py        # Main inference entrypoint (supports local directories and platform param.json)
├── train.py                    # Training & memory bank construction entrypoint (container platform spec)
├── start.sh                    # Container inference launch script
├── README.md                   # Project documentation (English)
├── README_zh.md                # Project documentation (Simplified Chinese)
├── COMPLIANCE.md               # Unsupervised & frozen-inference compliance checklist (English)
├── COMPLIANCE_zh.md            # Unsupervised & frozen-inference compliance checklist (Simplified Chinese)
└── requirements.txt            # Python dependencies
```

---

## Installation

Python 3.10 + CUDA (PyTorch 2.1.2 / CUDA 11.8 or compatible versions) is recommended:

```bash
# 1. Install PyTorch / torchvision matching your local CUDA version
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# 2. Install project dependencies
pip install -r requirements.txt
```

---

## Model Weights Preparation

This framework involves two types of weights:

1. **Pre-trained DINOv2 Backbones (Auto-downloaded, no manual placement required)**
   - When running inference or memory bank construction online, `timm` automatically downloads the official `vit_small_patch14_reg4_dinov2.lvd142m` (~84 MB) and `vit_base_patch14_reg4_dinov2.lvd142m` (~330 MB) checkpoints from Hugging Face.
   - Users behind restricted networks can configure a Hugging Face mirror:
     ```bash
     export HF_ENDPOINT=https://hf-mirror.com
     ```
   - For fully offline execution, pre-populate the cache directory and set:
     ```bash
     export HF_HUB_OFFLINE=1
     export HF_HUB_CACHE=/path/to/hf_cache
     ```

2. **30-Class Memory Bank Weights (Download Pre-built or Build Your Own)**
   - **Option A (Download Pre-built Memory Banks)**: Download `omniad_30cls_banks_v1.zip` from **[Releases](https://github.com/zhengmenghan1/DINOv2-MultiLayer-IAD/releases)** (the packaged `output.bin`, ~1.0 GB, containing only 30 `.pt` feature matrices and `index.json`, with no raw images), then extract it into `models/banks/` for immediate inference:
     ```bash
     mkdir -p models/banks
     unzip omniad_30cls_banks_v1.zip -d models/banks/
     ```
   - **Option B (Build Your Own from Normal Samples)**: Because this approach involves no gradient-based training and only extracts features from normal images, providing a directory of normal images for any category regenerates its `.pt` memory bank within seconds to tens of seconds.

---

## Dataset Structure

Organize local datasets using the layout below (the `data/` directory is ignored by `.gitignore` and will not be committed):

```text
data/omni-ad-30/
└── <category_name>/
    ├── train/
    │   └── good/           # Normal training images only
    │       ├── 000.png
    │       └── ...
    ├── test/
    │   ├── good/           # Normal test images
    │   └── <defect_type>/  # Defective test images
    └── ground_truth/
        └── <defect_type>/  # Pixel-level binary masks (dev-set evaluation only)
```

---

## Quick Start

### 1. Local Directory Inference

Ensure the corresponding `*.pt` memory bank files are placed under `models/banks/` (with internet access, unset offline mode so `timm` can auto-download the DINOv2 backbone):

```bash
HF_HUB_OFFLINE=0 python tools/run_inference.py \
  --input-dir ./data/omni-ad-30/lunch_box_lid/test \
  --output-dir ./outputs/preds \
  --banks ./models/banks \
  --config ./configs/per_class.yaml \
  --class-name lunch_box_lid
```

Windows PowerShell example:

```powershell
$env:HF_HUB_OFFLINE = "0"
python tools/run_inference.py `
  --input-dir .\data\omni-ad-30\lunch_box_lid\test `
  --output-dir .\outputs\preds `
  --banks .\models\banks `
  --config .\configs\per_class.yaml `
  --class-name lunch_box_lid
```

Inference outputs:
- `./outputs/preds/<image_name>.json`: Defect contour polygon predictions (`[]` for defect-free images);
- `./outputs/preds/reasoning.log`, `error_report.txt`: Inference progress logs and error records;
- `<pred-dir>/pred.json` and `<pred-dir>/pred_maps/test/*.npy`: Image-level anomaly scores and continuous pixel anomaly maps (can be disabled via `--no-pred`).

Common inference environment variables:
- `OMNIAD_PIPE=0`: Disable the multi-threaded inference pipeline;
- `OMNIAD_WORKERS=4`: Set the number of image decoding/resizing worker threads (1–4);
- `OMNIAD_NPY512=0`: Export score maps at native image resolution (by default, long side is resized to 512 while polygons are automatically mapped back to original coordinates);
- `OMNIAD_FORCE_FP32=1` / `OMNIAD_FORCE_CPU=1`: Force FP32 precision or CPU execution.

### 2. Docker Container Standard Entrypoints (Training / Platform Inference)

To run in a compatible Linux GPU container following the platform directory specification:

```bash
# Training & memory bank construction (mount /input read-only, /output writable)
docker run --rm --network none --gpus all \
  -v /absolute/train_input:/input:ro \
  -v /absolute/train_output:/output \
  --entrypoint /bin/bash \
  <your-docker-image>:<tag> \
  -c 'cd /root && python train.py'

# Inference (writes scoring outputs to /input/pred; do NOT mount /input read-only)
docker run --rm --network none --gpus all \
  -v /absolute/infer_input:/input \
  -v /absolute/infer_output:/output \
  --entrypoint /bin/bash \
  <your-docker-image>:<tag> \
  -c 'cd /home/apps/ats-reasoning-tool && sh start.sh /input/ /output/'
```

---

## Notes

- [train.py](train.py) is the container platform delivery entrypoint that reads from `/input` and writes to `/output` by default. For local non-container memory bank construction, adjust the top-level path constants `TOOL_DIR` / `OUT` as needed, or directly invoke `ViTFeatureExtractor` and `PatchBank` from `src/models/featbank/vit.py`.
- The per-class thresholds and post-processing hyperparameters in `configs/per_class.yaml` are reference operating points calibrated on the development set. When transferring to other production-line datasets, recalibrating thresholds on the corresponding validation set is recommended.
