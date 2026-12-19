"""Upgrade every saved model for the inspection system (see src/calibration.py). Safe to re-run.
  python -m src.upgrade_models [--data-root datasets/MVTecAD]
"""
import argparse
from pathlib import Path

from src.calibration import upgrade_ae, upgrade_patchcore
from src.patchcore import FeatureExtractor
from src.registry import data_root, list_models


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default=None)
    a = p.parse_args()
    root = Path(a.data_root) if a.data_root else data_root()
    ex = None
    for m in list_models():
        if m.kind != "mvtec":
            continue
        if not (root / m.product).exists():
            print(f"skip {m.model_id}: dataset folder for '{m.product}' not found under {root}")
            continue
        if m.family == "PatchCore":
            ex = ex or FeatureExtractor()
            r = upgrade_patchcore(m.path, ex, root, log=lambda x: None)
        else:
            r = upgrade_ae(m.path, root, log=lambda x: None)
        print(m.model_id, "->", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "model"})


if __name__ == "__main__":
    main()
