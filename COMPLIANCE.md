# COMPLIANCE.md — Compliance Redline Checklist (Single Source of Truth)

**English** | [简体中文](COMPLIANCE_zh.md)

> All code, container images, and documentation in this project must satisfy every rule listed below.
> Before making any code changes, locate the corresponding item here first and then implement accordingly.
> Basis: Official competition specification + two organizing committee supplementary notices (2026-08-18 official reply) + 2026-09-03 live ruling + 2026-09-11 committee confirmation.
> Last updated: 2026-09-20 (corrected the "Code Implementation Location" entries for C1/B3/D1–D8 — the previous table referenced non-existent files such as `state_logger.py`/`train_adapter.py`/`infer_adapter.py`/`tune_threshold.py`/`bench_infer.py` that did not match the actual implementation).

---

## A. Data Sources (Constraint 4)

| # | Rule | Code Implementation Location | Verification Method |
|---|---|---|---|
| A1 | Only the official Omni-AD dataset may be used (including augmentations/synthetic data derived solely from the official training set) | All paths in `src/datasets/omni_ad.py` are derived from `data_root`; no external path arguments are accepted | `tools/compliance_check.py` scans for hardcoded paths |
| A2 | External industrial anomaly detection datasets (MVTec AD / VisA / BTAD / MPDD / Real-IAD / MVTec LOCO / AnomalySeg, etc.) are strictly prohibited | None of these strings may appear in source code; `requirements` must not pull in packages depending on weights pre-trained on them | Static scan against keyword blocklist |
| A3 | **DTD (Describable Textures Dataset) is explicitly prohibited** (called out during the live Q&A ruling) | Same as above; keyword blocklist includes DTD | Static scan |
| A4 | Private enterprise/lab-collected industrial defect datasets are prohibited | No external data directories introduced | Static scan + manual review |
| A5 | Allowed: **official general-purpose** pre-trained weights such as ImageNet / DINOv3 / CLIP, and general segmentation weights such as COCO / ADE20k | `src/models/` uses official weights only; provenance is documented in `docs/pretrained_sources.md` for audit | Manual provenance verification |
| A6 | Any pre-trained weights that have been **self-supervised or fine-tuned on industrial anomaly datasets** must NOT be used | Verify official README / Hugging Face model cards before downloading weights | Manual verification + documentation |
| A7 | Data augmentation/generation must originate strictly from the official training set; defect images from elsewhere must never be used for synthesis | Augmentation modules may only read from `train/good` | Code review |

## B. Training Stage (Constraints 1 & 5)

| # | Rule | Code Implementation Location | Verification Method |
|---|---|---|---|
| B1 | Strictly unsupervised paradigm: training may **only** use normal samples | `TrainGoodDataset` hardcodes `train/good` and asserts at construction time that paths do not contain `test` | Runtime assertions + static scan |
| B2 | **The dev test set (including annotations) must never enter the training loop** | `DevDataset` hides labels by default; `train.py` does not import `DevDataset` | `tools/compliance_check.py` checks `train.py` imports |
| B3 | The dev set may only be used for validation, model selection, and threshold calibration | `tools/calibrate_thresholds.py` and `tools/recalibrate_from_banks.py` are standalone scripts producing `configs/per_class.yaml` | Code review |
| B4 | **Training across all 30 categories must use the exact same training image** ("training library" in platform docs refers to the training container/algorithm package, **not** the dataset); different images per category are prohibited; the image must support both single-class and mixed-class inputs | `train.py` supports `categories=all` (mixed-class input); the platform launches one training job per category dataset (30 categories = 30 jobs = 30 `output.bin` artifacts), which is native platform behavior rather than a custom split | Adapter-layer code review |

## C. Inference Stage (Constraint 5 — Most Error-Prone)

| # | Rule | Code Implementation Location | Verification Method |
|---|---|---|---|
| C1 | **Model must remain completely frozen during inference**: `model.eval()` + `torch.no_grad()`/`inference_mode()` | Platform entrypoint `tools/run_inference.py`: `@torch.inference_mode()` + `.eval()` inside `get_extractor()` + strict assertions in `BankRunner.__init__`; `src/compliance.py::frozen_inference` performs full fingerprinting in `src/infer.py` and self-test utilities (hashing 88 MB per image is too expensive for the per-image production chain) | Runtime assertions + static scan |
| C2 | BatchNorm running statistics **must not be updated** | Guaranteed by `model.eval()`; additionally asserts `not model.training` and that all BN layers with `track_running_stats` remain in eval mode | Runtime assertions |
| C3 | Memory bank must be **read-only** | After training-time construction, the bank sets `requires_grad_(False)` and allows read-only access; inference code contains no write branches | Code review + runtime assertions |
| C4 | **All forms of test-time adaptation are prohibited**: entropy minimization, pseudo-label self-training, memory bank updates, BN updates | No `optimizer`/`scheduler`/`backward` calls may appear on inference paths | Static scan: `infer.py` and all modules it imports must not contain `optimizer` / `loss.backward` |
| C5 | Pure forward-only TTAug (multi-scale / flip fusion) is permitted, but counts toward inference latency | Implemented as an optional toggle, disabled by default | Config option |
| C6 | Inference code **must never read** labels, masks, ground-truth anomaly scores, defect coordinates, or filenames/metadata containing anomaly indicators | `infer.py` consumes only image pixels, dimensions, channel count, and category ID | Static scan + manual review |
| C7 | Test-set annotations must never be returned as predictions | Output JSON must be generated strictly from model forward passes | Code review |

## D. Engineering & Delivery

| # | Rule | Code Implementation Location |
|---|---|---|
| D1 | Training log: `state.txt` (UTF-8), formatted as `Epoch(train) [14][7/7] Iter: … eta: … time: … memory: … loss:`, and must not contain `finish` prior to completion | `src/platform/train_log.py::TrainStateLog` (invoked by `docker/train.py`) |
| D2 | Model output must uniformly be named `output.bin` | `docker/train.py::write_outputs()` (zip archive of the `banks` directory) |
| D3 | Inference input `/input/param.json`: `algorithmType=103`, `trainImageSource=5`, custom parameters nested under `cnnParam` | `tools/run_inference.py::main()` (reads params and resolves `imagePath`/`modelPath`) |
| D4 | Inference output: one `<image_name>.json` per image written to `/output/`; **defect-free images must still output an empty array `[]`** | `src/platform/result_json.py::write_result_json()` |
| D5 | Inference log `/output/reasoning.log`: `reasoning start` → progress lines → `reasoning close success` | `src/platform/result_json.py::ReasoningLog` |
| D6 | End-to-end per-image inference latency **≤ 100 ms** (preprocessing + inference + post-processing) | `tools/latency_bench.py` (alongside `latency_budget.py` / `latency_average_budget.py`) |
| D7 | Peak inference VRAM **≤ 24 GB** without spikes/jitter | `tools/measure_vram.py`, plus platform `/output/start_env.log` |
| D8 | Container image zip **≤ 5 GB**, maximum 3 uploads per day | `tools/pack_upload.py` prints archive size and entry count after packaging |
| D9 | **No university/institution identifying information may appear in code, images, or docs** (violation incurs a 10-point penalty) | `tools/compliance_check.py` keyword scan (including git history and image build artifacts) |
| D10 | Final submitted image must **include both training and inference**; the committee will rerun to reproduce results (score variance across 3 runs ≤ 2%) | `docker/Dockerfile` installs both entrypoints; fixed random seeds |

## E. Open / Pending Items (Stay Vigilant)

| # | Item | Current Handling |
|---|---|---|
| E1 | Container size limit states 5 GB in documentation vs. 10 GB in screenshot (contradictory) | Prepared conservatively to stay within 5 GB |
| E2 | Platform PRO aggregation convention for AUPRO (equal-weight per connected component vs. area-weighted) is undisclosed | Both are implemented; equal-weight is default, switchable if local metrics diverge from platform |
| E3 | Whether platform pixel-level metrics pool across the full dataset is unconfirmed | Compute both locally and treat platform scores as authoritative |
| E4 | Only ~40% of the official dev/test set is publicly released | Treat local metrics as relative references only, not absolute indicators |

---

## Self-Check Workflow (Mandatory Before Every Submission)

```bash
# 1. Static compliance scan (institution info / external datasets / frozen inference)
.venv/Scripts/python.exe tools/compliance_check.py --root .

# 2. Inference compliance (runtime assertions simulating platform invocation)
.venv/Scripts/python.exe tools/compliance_check.py --runtime

# 3. Performance regression (100 ms / 24 GB redlines) — note: without local CUDA 11, only CPU numbers can be measured
.venv/Scripts/python.exe tools/latency_bench.py
.venv/Scripts/python.exe tools/measure_vram.py
```
