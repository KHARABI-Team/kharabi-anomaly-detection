#!/bin/bash
# PatchCore experiments 1-3 for every category (coreset ratios, data fractions, 3 coreset seeds). Resumable.
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
CATS=$($PY -c "from src.data import CATEGORIES; print(','.join(CATEGORIES))")  # KHARABI_CATEGORIES, or "all" = every category on disk
for c in $(echo $CATS | tr ',' ' '); do
  $PY -m src.train_patchcore --category $c --extra-seeds 43 44 2>&1 | tee -a experiments/train_patchcore_$c.log
done
