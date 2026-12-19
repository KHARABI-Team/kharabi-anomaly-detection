# KHARABI – industrial visual anomaly detection and inspection system 

KHARABI learns what a good product looks like from **defect-free images only** and flags anything that differs.
It compares a convolutional **autoencoder** baseline with **PatchCore** (frozen WideResNet-50-2 patch features +
coreset memory bank) on MVTec AD, and wraps PatchCore in a working inspection tool:

| Feature | What it does |
|---|---|
| Inspect | upload, camera snapshot or dataset sample → score, decision, heat map on a fixed colour scale, defect boxes, severity, latency |
| Explain | for every flagged region, the closest patch in normal memory and how far it is |
| Why is it an anomaly? | per region: where, how strongly, and what differs (lightness, colour ΔE, edges, shape) vs the closest normal patch, plus a rule-based possible cause (dark spot, line-like mark, colour change, ...) in the app, live view, batch table, PDF and dashboard |
| Compare | autoencoder and PatchCore side by side on the same image |
| Batch + PDF | a folder, many files or a .zip → table, CSV and a PDF inspection report |
| Live | production-line simulator (with live accuracy on labelled images), webcam stream, video file, browser snapshot |
| Teach a new product | 10–30 photos of good parts → a new PatchCore model in seconds (3.5 s for 20 photos), threshold = max(99th pct, mean + 2.33 sd) of leave-one-out scores |
| Operator feedback | "false alarm, this part is normal" adds the image's most novel patches to memory without retraining; logged and reversible |
| Dashboard | every decision in SQLite: KPIs, flag rate over time, score distribution, severity, review queue, CSV export |
| Fast mode | first 10 % of the 10 % memory bank = the 1 % coreset (image and pixel AUROC within 0.01, 1.8–2.1× faster on 2 CPU cores) |

Research prototype: results are candidate anomalies for **human review**, not a certified inspection system.

## Quick start (macOS, Linux, Windows)
```bash
cd KHARABI
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-lock.txt
```
1. **Data** (not in Git; CC BY-NC-SA 4.0, non-commercial): download MVTec AD (all 15 categories in one archive, or
   single categories) from <https://www.mvtec.com/company/research/datasets/mvtec-ad>, then
   `bash scripts/extract_mvtec.sh ~/Downloads` extracts every archive it finds into `datasets/MVTecAD/` and prints a
   check table (train / test / mask counts per category).
2. **ImageNet backbone weights** (not in Git):
   ```bash
   mkdir -p weights
   curl -L -o weights/wide_resnet50_racm-8234f177.pth https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-weights/wide_resnet50_racm-8234f177.pth
   ```
3. **Everything else, in one command** (skips models that already exist):
   ```bash
   bash scripts/run_full_pipeline.sh
   ```
4. **App**: `streamlit run app/app.py` → <http://localhost:8501>

Already trained models from an older version? Run `python -m src.upgrade_models` once: it adds the defect-box
threshold, the fast-mode thresholds and the patch sources for explanations (bank and image threshold unchanged).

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
| "Why" evaluation only | `python -m src.feature_experiments reasons --categories bottle,cable,tile` |
| "Why" reference study | `python -m src.reason_reference_study --categories bottle,cable,tile` |
| All 15 categories | `bash scripts/run_all_categories.sh` (see below) |
| Anomalib cross-check | `python -m src.train_patchcore_anomalib --category bottle` |
| Predict one image | `python -m src.predict_patchcore --model artifacts/models/pc_bottle.pt --image img.png` |
| Batch + PDF report | `python -m src.batch --model patchcore:bottle --input folder_or.zip --pdf report.pdf --csv out.csv` |
| Teach a product (CLI) | `python -m src.teach --name "Blue pen" --images folder_of_good_photos` |
| Teach threshold-rule study (validation only) | `python -m src.teach_rule_study` |
| Tests | `python -m pytest -q tests` |

Categories default to `bottle,cable,carpet`; override with `KHARABI_CATEGORIES=bottle,cable,tile`, or
`KHARABI_CATEGORIES=all` for every category that is in `datasets/MVTecAD`.
Other settings: `KHARABI_DATA_ROOT` (dataset folder), `KHARABI_DB` (history database),
`KHARABI_NN_BACKEND=faiss` (use FAISS instead of the default PyTorch nearest-neighbour search).

## Protocol
train = 80 % of `train/good`, validation = 20 % (seed 42, manifests in `experiments/manifests/`), test = official
test split, used only for final evaluation. Thresholds = 99th percentile of **normal validation** scores
(leave-one-out scores for taught products). Nested data-fraction subsets are prefixes of the shuffled train list.

## Project layout
```
app/app.py                 Streamlit entry point (multipage)
app/views/*.py             inspect, batch, live, teach, models, dashboard, about
app/kharabi_ui.py          shared widgets and charts
src/data.py                manifests, preprocessing, cached arrays
src/autoencoder.py, train_ae.py, predict_ae.py
src/patchcore.py           features, greedy coreset, exact NN search (PyTorch; FAISS optional)
src/train_patchcore.py     experiments 1-3, saves the deployment model
src/engine.py              inference engine used by app, CLI and experiments
src/regions.py, render.py  defect regions, severity, overlays
src/teach.py, feedback.py  teach a product (LOO threshold); operator feedback (incremental coreset)
src/calibration.py, upgrade_models.py
src/reasons.py             "why is it an anomaly?": measured differences + rule-based possible cause
src/history.py, batch.py, report_pdf.py
src/evaluate.py            AUROC, AUPRO, thresholded metrics, bootstrap CI
src/feature_experiments.py, feature_figures.py, visualization.py
tests/                     unit, integration and app tests
```

## All 15 MVTec AD categories
```bash
bash scripts/extract_mvtec.sh ~/Downloads          # once: extract + check
bash scripts/run_all_categories.sh                 # PatchCore + autoencoder for every category found
WITH_AE=0 bash scripts/run_all_categories.sh       # PatchCore only: about 1 hour instead of 4-7 hours
streamlit run app/app.py                           # every trained category appears under Product
```
The script is resumable (existing models are skipped), so Ctrl+C and rerun is safe. Rough times on an M-series
MacBook Air, measured on bottle, cable and carpet: PatchCore experiments 2–4 min per category (longer for hazelnut and
screw, which have the most training images), autoencoder 10–26 min, upgrade about 1 min. Figures switch to grey
lines with the mean in blue and `reports/tables/main_results.csv` gets a mean row when there are more than three
categories.
Small-sample warning: toothbrush has only 60 normal training images, so its threshold comes from 12 validation images
(roughly the maximum of 12 scores); treat its recall and false-alarm rate as rough.

## Updating an existing KHARABI folder
Unzip this archive over your existing folder. It contains code, scripts, tests, the new feature-evaluation results
and figures with new names only: your `datasets/`, `weights/`, `artifacts/models/`, `experiments/results*.csv`,
`experiments/latency.csv`, manifests and figures are not in the zip, so nothing of yours is overwritten. Then run
`python -m src.upgrade_models` once and `streamlit run app/app.py`.

## Troubleshooting
* **macOS crash after "greedy coreset …" (older version)**: FAISS and PyTorch each load an OpenMP runtime. This
  version searches with PyTorch by default and sets `KMP_DUPLICATE_LIB_OK=TRUE`, so no extra exports are needed.
* **zsh: no matches found** when moving files: zsh aborts the whole command if a `*` matches nothing; move files one
  by one or quote the pattern.
* **Webcam does not open on macOS**: allow camera access for Terminal / VS Code in System Settings → Privacy.
* **Fast mode, boxes or explanations greyed out**: run `python -m src.upgrade_models` (needs the dataset).

## Deviations and limitations
* Main benchmark on official MVTec AD bottle, cable, carpet; feature evaluation in the development workspace on
  bottle, cable, tile (same counts, sizes and masks as the official set). The other 12 categories are supported and
  tested on synthetic results, but their numbers come from your own run.
* PatchCore is a re-implementation cross-checked against Anomalib 2.7.1 on bottle (pixel AUROC 0.9849 vs 0.9855).
* CPU-only: peak GPU memory is not measured; memory-bank size is reported instead.
* One autoencoder seed; thresholds from 41–56 normal validation images, so recall and FPR are noisy.
* "Possible cause" is a rule over four measurements, not a classifier: it matched the defect type for 60 % of held-out
  real defects (36 % for shuffled hints), worst on bottle (37 %, breaks look like bright spots) and tile rough (13 %).
* Severity is a transparent rule, not a calibrated scale. Feedback lowers scores; a wrongly confirmed defect
  would be accepted afterwards, so feedback is logged, attributed and reversible.

## Licences and ethics
MVTec AD is CC BY-NC-SA 4.0 (non-commercial, share-alike); models trained on it inherit these terms. Check the
ImageNet weight licence before any commercial use. Decisions are for human review; never use for safety-critical
release decisions.
