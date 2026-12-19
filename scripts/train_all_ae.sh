#!/bin/bash
# Train the autoencoder baseline for every category (sequential; CPU). Categories: KHARABI_CATEGORIES or the default.
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
CATS=$($PY -c "from src.data import CATEGORIES; print(','.join(CATEGORIES))")  # KHARABI_CATEGORIES, or "all" = every category on disk
for c in $(echo $CATS | tr ',' ' '); do
  $PY -m src.train_ae --category $c --epochs 30 2>&1 | tee -a experiments/train_ae_$c.log
done
