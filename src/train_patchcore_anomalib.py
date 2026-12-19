"""PatchCore via the Anomalib library (guide section 6) - used as an independent cross-check of
`src/patchcore.py` on the SAME training images.

Differences vs. the guide's template (required because this environment cannot reach the usual weight
hosts): the ImageNet weights are loaded from the local timm checkpoint into the Anomalib backbone
(`pre_trained=False` + manual `load_state_dict`), and the training folder is staged with symlinks to the
manifest's train split so Anomalib sees exactly the 80 % normal images used elsewhere.

  python -m src.train_patchcore_anomalib --category bottle --coreset-ratio 0.1
"""
import argparse
import json
import os
import shutil
from pathlib import Path

import torch

from src.data import ROOT, make_manifest

WEIGHTS = ROOT / "weights" / "wide_resnet50_racm-8234f177.pth"


def _link(src, dst):
    # Anomalib rejects files whose resolved path is outside the dataset root -> hard-link (fallback: copy)
    src = Path(src).resolve()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def stage(category, data_root):
    data_root = Path(data_root).resolve()
    man = make_manifest(data_root, category)
    st = ROOT / "artifacts" / "anomalib_stage"
    cat = st / category
    if cat.exists():
        shutil.rmtree(cat)
    (cat / "train" / "good").mkdir(parents=True)
    for rel in man["train"]:
        _link(data_root / rel, cat / "train" / "good" / Path(rel).name)
    for split in ("test", "ground_truth"):  # real dirs + per-file symlinks (Anomalib globbing skips dir symlinks)
        for f in (data_root / category / split).resolve().rglob("*.png"):
            dst = cat / split / f.relative_to((data_root / category / split).resolve())
            dst.parent.mkdir(parents=True, exist_ok=True)
            _link(f, dst)
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", default="bottle")
    ap.add_argument("--data-root", default="datasets/MVTecAD")
    ap.add_argument("--coreset-ratio", type=float, default=0.10)
    ap.add_argument("--batch-size", type=int, default=8)
    a = ap.parse_args()

    from anomalib.data import MVTecAD
    from anomalib.engine import Engine
    from anomalib.models import Patchcore

    root = stage(a.category, a.data_root)
    dm = MVTecAD(root=root, category=a.category, train_batch_size=a.batch_size, eval_batch_size=a.batch_size,
                 num_workers=0, seed=42)
    model = Patchcore(backbone="wide_resnet50_2", layers=["layer2", "layer3"], pre_trained=False,
                      coreset_sampling_ratio=a.coreset_ratio, num_neighbors=1,
                      pre_processor=Patchcore.configure_pre_processor(image_size=(256, 256)))
    sd = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    fe = model.model.feature_extractor.feature_extractor
    res = fe.load_state_dict(sd, strict=False)
    missing = [k for k in res.missing_keys if not k.startswith("fc.")]
    assert not missing, f"backbone keys not loaded: {missing[:5]}"
    print("loaded ImageNet weights into Anomalib backbone; ignored (head) keys:", res.unexpected_keys[:2])
    engine = Engine(default_root_dir=str(ROOT / "artifacts" / "anomalib_runs"), accelerator="cpu", devices=1)
    engine.fit(model=model, datamodule=dm)
    results = engine.test(model=model, datamodule=dm)
    print("ANOMALIB RESULTS", results)
    out = ROOT / "experiments" / f"anomalib_{a.category}.json"
    out.write_text(json.dumps(results, indent=1, default=float))


if __name__ == "__main__":
    main()
