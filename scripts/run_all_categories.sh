#!/bin/bash
# Train and evaluate every MVTec AD category found in datasets/MVTecAD (up to all 15). Resumable: models that
# already exist are skipped, so you can stop with Ctrl+C and run it again later.
#   bash scripts/run_all_categories.sh                 PatchCore + autoencoder for all categories
#   WITH_AE=0 bash scripts/run_all_categories.sh       PatchCore only (much faster; the app then offers PatchCore only)
#   WITH_FEATURES=1 bash scripts/run_all_categories.sh also rerun the section-8 feature experiments for all categories
# Rough times on an M-series MacBook Air: PatchCore 2-4 min, autoencoder 10-26 min, upgrade about 1 min per category.
set -e
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
export KHARABI_CATEGORIES=${KHARABI_CATEGORIES:-all}
export KMP_DUPLICATE_LIB_OK=TRUE
CATS=$($PY -c "from src.data import CATEGORIES; print(','.join(CATEGORIES))")
[ -n "$CATS" ] || { echo "No categories found in datasets/MVTecAD - run scripts/extract_mvtec.sh first"; exit 1; }
echo "Categories: $CATS"
mkdir -p experiments/logs
for c in $(echo $CATS | tr ',' ' '); do
  echo "== $c"
  [ -f artifacts/models/pc_$c.pt ] || $PY -m src.train_patchcore --category $c --extra-seeds 43 44 2>&1 | tee -a experiments/logs/train_patchcore_$c.log
  if [ "${WITH_AE:-1}" = 1 ]; then
    [ -f artifacts/models/ae_$c.pth ] || $PY -m src.train_ae --category $c --epochs 30 2>&1 | tee -a experiments/logs/train_ae_$c.log
  fi
done
$PY -m src.upgrade_models                  # defect-box thresholds, fast mode, explanations, reasons
[ "${WITH_AE:-1}" = 1 ] && $PY -m src.run_experiments eval-ae
$PY -m src.run_experiments latency         # best on an idle machine
$PY -m src.run_experiments aggregate
$PY -m src.visualization                   # per-category figures + reports/tables/main_results.csv (with a mean row)
if [ "${WITH_FEATURES:-0}" = 1 ]; then
  $PY -m src.feature_experiments all --categories $CATS
  $PY -m src.feature_figures
fi
OMP_NUM_THREADS=1 $PY -m pytest -q tests
echo "Done. Start the app with: KHARABI_CATEGORIES=all streamlit run app/app.py"
