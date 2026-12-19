# KHARABI – Industrial Visual Anomaly Detection and Inspection System

KHARABI learns what a good product looks like from **defect-free images only** and flags anything that differs. It compares a convolutional **autoencoder** baseline with **PatchCore** (frozen WideResNet-50-2 patch features + coreset memory bank) on the MVTec AD benchmark, and wraps PatchCore in a working inspection tool.

**Project highlights**

| Result | Measured value |
|---|---:|
| PatchCore mean image AUROC, all 15 MVTec AD categories | **0.983** |
| Mean pixel AUROC | **0.979** |
| Mean AUPRO | **0.928** |
| Median inference time reported in the project overview | **85 ms/image** |
| 1% coreset mean latency (category-median average) | **50 ms/image** |
| Teach a new product from 20 good photos | **about 3.5 seconds** |
| Requirements fully met | **21 / 25** |

The exact per-category benchmark and the scope of the application-level tests are provided below. These are research-prototype results: predictions are candidate anomalies for **human review**, not a certified inspection system.

## Features

| Feature | What it does |
|---|---|
| Inspect | Upload, camera snapshot or dataset sample → score, decision, heat map on a fixed colour scale, defect boxes, severity and latency |
| Explain | For every flagged region, show the closest patch in normal memory and its distance |
| Why is it an anomaly? | Per region: location, anomaly strength and measured differences (lightness, colour ΔE, edges and shape) versus the closest normal patch, plus a rule-based possible cause (dark spot, line-like mark, colour change, etc.) in the app, live view, batch table, PDF and dashboard |
| Compare | Autoencoder and PatchCore side by side on the same image |
| Batch + PDF | A folder, multiple files or a `.zip` → table, CSV and PDF inspection report |
| Live | Production-line simulator (with live accuracy on labelled images), webcam stream, video file and browser snapshot |
| Teach a new product | 10–30 photos of good parts → a new PatchCore model in seconds (about 3.5 s for 20 photos); threshold = `max(Q99, mean + 2.326 × sd)` of leave-one-out scores |
| Operator feedback | “False alarm, this part is normal” adds the image's most novel patches to a separate feedback memory without retraining; logged and reversible |
| Dashboard | Every decision in SQLite: KPIs, flag rate over time, score distribution, severity, review queue and CSV export |
| Fast mode | The first 10% of the 10% memory bank is the 1% coreset, allowing one stored model to support both modes |

## Benchmark results

### MVTec AD evaluation

PatchCore was evaluated on all 15 official MVTec AD categories. The dataset contains five texture categories and ten object categories.

| Dataset split / property | Count |
|---|---:|
| Defect-free training images | 3,629 |
| Test images | 1,725 |
| Defective test images with pixel masks | 1,258 |
| Categories | 15 (5 textures + 10 objects) |

### PatchCore results by category

The following results use the 10% coreset memory bank. Latency is the reported per-category median on the MacBook Air.

| Category | Image AUROC | Pixel AUROC | AUPRO | Latency (ms) |
|---|---:|---:|---:|---:|
| bottle | 1.000 | 0.985 | 0.943 | 65 |
| cable | 0.983 | 0.984 | 0.927 | 83 |
| capsule | 0.992 | 0.990 | 0.921 | 86 |
| carpet | 0.988 | 0.991 | 0.948 | 140 |
| grid | 0.986 | 0.980 | 0.918 | 96 |
| hazelnut | 1.000 | 0.988 | 0.946 | 120 |
| leather | 1.000 | 0.992 | 0.976 | 85 |
| metal nut | 0.998 | 0.986 | 0.940 | 79 |
| pill | 0.938 | 0.980 | 0.949 | 91 |
| screw | 0.961 | 0.989 | 0.945 | 98 |
| tile | 1.000 | 0.954 | 0.866 | 81 |
| toothbrush | 0.931 | 0.989 | 0.879 | 57 |
| transistor | 0.996 | 0.972 | 0.944 | 78 |
| wood | 0.990 | 0.932 | 0.884 | 92 |
| zipper | 0.980 | 0.980 | 0.927 | 95 |
| **Mean** | **0.983** | **0.979** | **0.928** | **90** |

Twelve categories reach an image AUROC of at least 0.98. The lowest image AUROC values are toothbrush (0.931), pill (0.938) and screw (0.961). Localisation is comparatively weaker on wood and tile, where defects can blend into strong natural texture. Toothbrush has only 12 normal validation images, so its threshold and measured false-alarm behaviour are less stable.

### Autoencoder versus PatchCore

The baseline comparison was run on bottle, cable and carpet using their official test sets.

| Category | Model | Image AUROC | Pixel AUROC | AUPRO |
|---|---|---:|---:|---:|
| bottle | Autoencoder | 0.710 | 0.746 | 0.422 |
| bottle | PatchCore | **1.000** | **0.985** | **0.943** |
| cable | Autoencoder | 0.384 | 0.466 | 0.252 |
| cable | PatchCore | **0.983** | **0.984** | **0.927** |
| carpet | Autoencoder | 0.350 | 0.566 | 0.253 |
| carpet | PatchCore | **0.988** | **0.991** | **0.948** |

PatchCore outperformed the autoencoder on all three comparison categories. On cable and carpet, the autoencoder's image AUROC was below 0.5: its reconstruction error did not reliably separate defective regions from normal ones.

### Coreset size: speed–accuracy trade-off

Mean over all 15 categories. Latency is the mean of the per-category median times.

| Coreset size | Image AUROC | Pixel AUROC | AUPRO | Latency |
|---|---:|---:|---:|---:|
| 1% | 0.985 | 0.978 | 0.923 | 50 ms |
| 5% | 0.985 | 0.980 | 0.928 | 70 ms |
| 10% | 0.983 | 0.980 | 0.928 | 86 ms |
| 25% | 0.983 | 0.978 | 0.925 | 160 ms |

Reducing the memory bank from 10% to 1% reduced the reported mean latency from 86 ms to 50 ms. Across individual categories, the maximum absolute image-AUROC change was 0.021 and the maximum pixel-AUROC change was 0.01. The 1% bank is therefore used as the app's fast mode; it is a useful speed–accuracy trade-off, not a guarantee of identical results for every category.

### Effect of fewer normal training images

The following image-AUROC results are averaged over 14 categories; selected categories are shown to illustrate how data requirements vary.

| Share of normal training images | 10% | 25% | 50% | 100% |
|---|---:|---:|---:|---:|
| Mean image AUROC (14 categories) | 0.934 | 0.967 | 0.978 | 0.982 |
| screw | 0.666 | 0.917 | 0.951 | 0.961 |
| capsule | 0.848 | 0.908 | 0.980 | 0.992 |
| cable | 0.921 | 0.973 | 0.972 | 0.983 |
| leather | 1.000 | 1.000 | 1.000 | 1.000 |

Fewer normal examples affected categories differently. Textures such as leather, tile and carpet were comparatively robust with fewer images, while objects with greater pose variation—such as screw, capsule and cable—benefited from more normal training examples.

## Application-level validation

The following feature measurements were made on bottle, cable and tile in the development workspace, using two CPU cores unless otherwise stated.

| Feature | Observed result |
|---|---|
| Teach a new product | 20 photos processed in about 3.5 s. Image AUROC: 1.000 (bottle), 0.930 (cable), 1.000 (tile). Validation-normal false-alarm rate: 3.1% against a 1% target. |
| Operator feedback | Under a strong lighting change, one confirmed false alarm reduced bottle false alarms from 20/20 to 0/20. For cable, five confirmations reduced false alarms from 43 to 29 out of 58. The original test results remained unchanged. |
| Defect boxes | 66% (cable) to 96% (bottle) of ground-truth defect regions were found; 93–99% of generated boxes overlapped a real defect. |
| “Why” explanation | The named possible cause matched the real defect type for 60% of held-out defects, compared with 36% for shuffled cause hints. The darker/brighter direction agreed with the mask 85% of the time. |
| Batch and PDF | A batch of 150 cable images generated a 15-page PDF report. |
| Video tests | Across 12 test videos, clean-video runs detected 18/18 defects with 0/30 false alarms. Sensor noise caused all 10 false alarms in the bottle video test. |

The possible-cause output is a rule-based hint from measured features, not a trained defect classifier or a confirmed diagnosis. The measurements above apply to the stated test setup and should not be generalised to every product or production line.

## Quick start (macOS, Linux, Windows)

```bash
cd KHARABI
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-lock.txt
```

1. **Data** (not included in Git; CC BY-NC-SA 4.0, non-commercial): download MVTec AD (all 15 categories in one archive, or single categories) from <https://www.mvtec.com/company/research/datasets/mvtec-ad>, then run:
   ```bash
   bash scripts/extract_mvtec.sh ~/Downloads
   ```
   This extracts every archive it finds into `datasets/MVTecAD/` and prints a check table (train / test / mask counts per category).
2. **ImageNet backbone weights** (not included in Git):
   ```bash
   mkdir -p weights
   curl -L -o weights/wide_resnet50_racm-8234f177.pth https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-weights/wide_resnet50_racm-8234f177.pth
   ```
3. **Run the pipeline** (skips models that already exist):
   ```bash
   bash scripts/run_full_pipeline.sh
   ```
4. **Launch the app**:
   ```bash
   streamlit run app/app.py
   ```
   Open <http://localhost:8501>.

Already have trained models from an older version? Run `python -m src.upgrade_models` once. It adds the defect-box threshold, fast-mode thresholds and patch sources for explanations; the bank and image threshold remain unchanged.

## Commands

| Step | Command |
|---|---|
| Train autoencoder | `python -m src.train_ae --category bottle --epochs 30` |
| PatchCore experiments 1–3 | `python -m src.train_patchcore --category bottle --extra-seeds 43 44` |
| Upgrade / calibrate models | `python -m src.upgrade_models` |
| Autoencoder test evaluation | `python -m src.run_experiments eval-ae` |
| Latency benchmark | `python -m src.run_experiments latency` |
| Collect results + figures | `python -m src.run_experiments aggregate && python -m src.visualization` |
| Feature evaluation (report §8) | `python -m src.feature_experiments all` then `python -m src.feature_figures` |
| “Why” evaluation only | `python -m src.feature_experiments reasons --categories bottle,cable,tile` |
| “Why” reference study | `python -m src.reason_reference_study --categories bottle,cable,tile` |
| All 15 categories | `bash scripts/run_all_categories.sh` (see below) |
| Anomalib cross-check | `python -m src.train_patchcore_anomalib --category bottle` |
| Predict one image | `python -m src.predict_patchcore --model artifacts/models/pc_bottle.pt --image img.png` |
| Batch + PDF report | `python -m src.batch --model patchcore:bottle --input folder_or.zip --pdf report.pdf --csv out.csv` |
| Teach a product (CLI) | `python -m src.teach --name "Blue pen" --images folder_of_good_photos` |
| Teach threshold-rule study (validation only) | `python -m src.teach_rule_study` |
| Tests | `python -m pytest -q tests` |

Categories default to `bottle,cable,carpet`; override with `KHARABI_CATEGORIES=bottle,cable,tile`, or use `KHARABI_CATEGORIES=all` for every category found in `datasets/MVTecAD`.

Other settings:

- `KHARABI_DATA_ROOT`: dataset folder
- `KHARABI_DB`: history database
- `KHARABI_NN_BACKEND=faiss`: use FAISS instead of the default PyTorch nearest-neighbour search

## Protocol and metrics

- **Training / validation:** normal `train/good` images are split 80 / 20 (seed 42); manifests are saved in `experiments/manifests/`.
- **Test:** the official MVTec AD test split is reserved for final evaluation and is not used for training or threshold selection.
- **Preprocessing:** RGB images are resized to 256 × 256 and normalised with ImageNet statistics.
- **Threshold:** the image threshold is the 99th percentile of normal validation image scores. Defect images are not used to train the model or choose thresholds.
- **Pixel threshold / boxes:** connected regions are formed where the anomaly map exceeds a pixel threshold calibrated from validation-normal maps.
- **Metrics:** image AUROC for detection; pixel AUROC and AUPRO (up to 30% false-positive rate) for localisation; precision, recall, F1 and false-positive rate at the calibrated threshold; latency and memory-bank size for efficiency. Image-AUROC uncertainty is estimated with bootstrapped 95% intervals in the experiments.
- **Data fractions:** nested subsets are prefixes of the shuffled training list.
- **Taught products:** because there is no separate validation split, the threshold is `max(Q99, mean + 2.326 × sd)` from leave-one-out scores.

## Project layout

```text
app/app.py                 Streamlit entry point (multipage)
app/views/*.py             inspect, batch, live, teach, models, dashboard, about
app/kharabi_ui.py          shared widgets and charts
src/data.py                manifests, preprocessing, cached arrays
src/autoencoder.py, train_ae.py, predict_ae.py
src/patchcore.py           features, greedy coreset, exact NN search (PyTorch; FAISS optional)
src/train_patchcore.py     experiments 1–3, saves the deployment model
src/engine.py              inference engine used by app, CLI and experiments
src/regions.py, render.py  defect regions, severity, overlays
src/teach.py, feedback.py  teach a product (LOO threshold); operator feedback (incremental coreset)
src/calibration.py, upgrade_models.py
src/reasons.py             measured differences + rule-based possible cause
src/history.py, batch.py, report_pdf.py
src/evaluate.py            AUROC, AUPRO, thresholded metrics, bootstrap CI
src/feature_experiments.py, feature_figures.py, visualization.py
tests/                     unit, integration and app tests
```

## All 15 MVTec AD categories

```bash
bash scripts/extract_mvtec.sh ~/Downloads          # extract + check once
bash scripts/run_all_categories.sh                 # PatchCore + autoencoder for every category found
WITH_AE=0 bash scripts/run_all_categories.sh        # PatchCore only
streamlit run app/app.py                            # trained categories appear under Product
```

The script is resumable: existing models are skipped, so it is safe to stop and rerun. The project presentation reports roughly 2–4 minutes of PatchCore experiments per category and 10–26 minutes for autoencoder training on an M-series MacBook Air, with longer runs for categories such as hazelnut and screw. `WITH_AE=0` skips autoencoder training when only PatchCore models are needed.

## Updating an existing KHARABI folder

Unzip the update archive over the existing folder. It contains code, scripts, tests, new feature-evaluation results and figures with new names only. Your `datasets/`, `weights/`, `artifacts/models/`, `experiments/results*.csv`, `experiments/latency.csv`, manifests and figures are not included, so they are not overwritten. Then run:

```bash
python -m src.upgrade_models
streamlit run app/app.py
```

## Troubleshooting

- **macOS crash after “greedy coreset …” (older version):** FAISS and PyTorch can each load an OpenMP runtime. This version searches with PyTorch by default and sets `KMP_DUPLICATE_LIB_OK=TRUE`, so extra exports should not be needed.
- **`zsh: no matches found` when moving files:** zsh aborts a command if a `*` matches nothing; move files individually or quote the pattern.
- **Webcam does not open on macOS:** allow camera access for Terminal / VS Code in System Settings → Privacy.
- **Fast mode, boxes or explanations are greyed out:** run `python -m src.upgrade_models` (requires the dataset).

## Limitations and future work

- MVTec AD is a single, controlled benchmark. Results on other industrial datasets and real production lines have not been established.
- The autoencoder comparison was conducted on bottle, cable and carpet; the detailed feature evaluations were conducted on bottle, cable and tile. The all-15-category benchmark table above is for PatchCore.
- PatchCore was cross-checked against Anomalib 2.7.1 on bottle (pixel AUROC 0.9849 vs 0.9855), but the project implementation is not a full Anomalib integration.
- Thresholds are estimated from a limited number of normal validation images (12–78 in the reported runs), so false-alarm rates and recall can vary. Toothbrush is particularly uncertain because it has only 12 validation images.
- The system is based on visual patch similarity and may miss logical defects, such as swapped cable wires, that do not create an unusual local appearance.
- Images must be captured under a setup similar to the taught/training images. A new background, camera angle or lighting condition can make an otherwise normal product appear unfamiliar; teach the product again for a changed setup.
- The possible-cause explanation is a rule over four measurements, not a classifier. Its match rate was 60% on held-out real defects (36% for shuffled hints); performance varied by defect type and category.
- Severity is a transparent rule, not a calibrated risk scale. Operator feedback can lower anomaly scores; a defect incorrectly confirmed as normal could subsequently be accepted. Feedback is attributed, logged and reversible, but should be reviewed carefully.
- Webcam inspection was not verified on a real camera in the reported requirement audit. Video and simulator tests do not establish production-line reliability.
- GPU timing and GPU memory use were not measured. Memory-bank size is reported instead.

**Future work:** GPU benchmarking and ONNX export; stronger reconstruction baselines such as DRAEM; robustness evaluation on MVTec AD 2 and VisA; logical-anomaly handling; and alternative pretrained features such as DINOv2.

## Requirements verification

The project verification recorded **21 of 25 requirements fully met**, with four partly met. Fifteen automated tests passed with the pinned lock file. The main partial items were the Anomalib implementation (cross-check only), the absence of GPU-memory measurements, and webcam testing on a real camera. Refer to the project report/presentation for the requirement-by-requirement evidence.

## Licences and ethics

- MVTec AD is licensed under **CC BY-NC-SA 4.0** and is for non-commercial use under those terms. Models trained on it inherit the applicable dataset terms; check the dataset licence before redistribution or commercial use.
- Check the ImageNet backbone-weight licence before any commercial use.
- KHARABI is a research prototype. Its outputs are candidate anomalies for human review and must not be used as the sole basis for safety-critical release decisions.

## References

1. P. Bergmann et al., “MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection,” CVPR, 2019.
2. K. Roth et al., “Towards Total Recall in Industrial Anomaly Detection,” CVPR, 2022 (PatchCore).
3. P. Bergmann et al., “The MVTec Anomaly Detection Dataset: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection,” IJCV, 2021 (AUPRO).
4. S. Akçay et al., “Anomalib: A Deep Learning Library for Anomaly Detection,” ICIP, 2022.
5. S. Zagoruyko and N. Komodakis, “Wide Residual Networks,” BMVC, 2016. 
