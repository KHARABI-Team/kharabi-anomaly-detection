#!/bin/bash
# Everything after the data and weights are in place. Skips models that already exist.
# Usage: bash scripts/run_full_pipeline.sh            (categories: bottle,cable,carpet)
#        KHARABI_CATEGORIES=bottle,cable,tile bash scripts/run_full_pipeline.sh
set -e
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
CATS=$($PY -c "from src.data import CATEGORIES; print(','.join(CATEGORIES))")  # KHARABI_CATEGORIES, or "all" = every category on disk
mkdir -p experiments/logs
for c in $(echo $CATS | tr ',' ' '); do
  [ -f artifacts/models/ae_$c.pth ] || $PY -m src.train_ae --category $c --epochs 30
  [ -f artifacts/models/pc_$c.pt ]  || $PY -m src.train_patchcore --category $c --extra-seeds 43 44
done
$PY -m src.upgrade_models                              # defect-box thresholds, fast mode, explanations
$PY -m src.run_experiments eval-ae
$PY -m src.run_experiments latency                     # run on an idle machine
$PY -m src.run_experiments aggregate
$PY -m src.visualization
$PY -m src.feature_experiments all --categories $CATS  # section 8 of the report (about 1 hour on 2 cores)
$PY -m src.feature_figures
OMP_NUM_THREADS=1 $PY -m pytest -q tests
echo "Done. Start the app with: streamlit run app/app.py"
