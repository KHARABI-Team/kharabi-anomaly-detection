"""Teach a new product from a handful of normal photos (feature F1) - no defect images, no training loop.

PatchCore needs no gradient training: the memory bank is a coreset of the photos' patch features. The
only design question with few photos is the threshold, because there is no separate validation set.
KHARABI uses leave-one-out (LOO): each photo is scored against the memory bank with that photo's own
patches removed, which is an out-of-sample normal score. With 5-20 photos the 99th percentile of the
LOO scores is effectively their maximum and under-estimates the tail: on held-out normal validation
images of bottle, cable and tile it gave 5.2 % false alarms on average (target 1 %). The rule used is
therefore max(99th percentile, mean + 2.326 sd) of the LOO scores (a Gaussian 99 % bound), chosen on
validation normals only (src/teach_rule_study.py): 3.1 % on average. More photos help.

  python -m src.teach --name "Blue pen" --images path/to/folder_of_good_photos
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.data import IMG_EXT, SEED, preprocess_pil
from src.evaluate import calibrate_threshold
from src.patchcore import FeatureExtractor, embed_images, greedy_coreset, patch_scores_to_maps
from src.registry import CUSTOM_DIR, slugify

PATCHES = 32 * 32
MIN_IMAGES = 5
Z99 = 2.326


def loo_threshold(scores) -> float:
    """max(empirical 99th percentile, mean + 2.326 sd) of leave-one-out scores."""
    s = np.asarray(scores, dtype=np.float64)
    return float(max(np.quantile(s, 0.99), s.mean() + Z99 * s.std(ddof=1)))


@torch.inference_mode()
def loo_scores(feats: torch.Tensor, bank: torch.Tensor, bank_img: torch.Tensor):
    """feats [N,32,32,D]; bank [M,D]; bank_img [M] = source photo of each bank row.
    Returns LOO image scores [N] and LOO map maxima [N]."""
    bn = (bank * bank).sum(1)
    scores, map_max = [], []
    for i in range(feats.shape[0]):
        q = feats[i].reshape(-1, feats.shape[-1])
        d2 = torch.addmm(bn.unsqueeze(0), q, bank.T, beta=1.0, alpha=-2.0).add_((q * q).sum(1, keepdim=True))
        d2[:, bank_img == i] = float("inf")
        d = d2.min(1).values.clamp_min_(0).sqrt_().reshape(1, 32, 32)
        scores.append(float(d.max()))
        map_max.append(float(patch_scores_to_maps(d)[0].max()))
    return np.array(scores), np.array(map_max)


def build_model(images: np.ndarray, extractor: FeatureExtractor, ratio: float = 0.10, seed: int = SEED,
                progress=lambda frac, msg: None) -> tuple[dict, dict]:
    """images uint8 [N,256,256,3] (normal only). Returns (checkpoint dict, report dict)."""
    n = len(images)
    if n < MIN_IMAGES:
        raise ValueError(f"need at least {MIN_IMAGES} normal photos, got {n}")
    t0 = time.perf_counter()
    progress(0.05, f"Extracting patch features from {n} photos")
    feats = embed_images(extractor, images)
    t1 = time.perf_counter()
    flat = feats.reshape(-1, feats.shape[-1])
    k = max(1, int(ratio * flat.shape[0]))
    progress(0.45, f"Selecting a {ratio:.0%} coreset memory bank ({k:,} of {flat.shape[0]:,} patches)")
    order = greedy_coreset(flat, k, seed)
    t2 = time.perf_counter()
    bank, bank_img = flat[order], order // PATCHES
    progress(0.75, "Calibrating thresholds by leave-one-out")
    s_full, m_full = loo_scores(feats, bank, bank_img)
    fast_rows = max(1, k // 10)
    s_fast, m_fast = loo_scores(feats, bank[:fast_rows], bank_img[:fast_rows])
    t3 = time.perf_counter()
    ck = dict(bank=bank.contiguous(), threshold=loo_threshold(s_full), pixel_threshold=loo_threshold(m_full),
              fast=dict(rows=int(fast_rows), threshold=loo_threshold(s_fast), pixel_threshold=loo_threshold(m_fast),
                        coreset_ratio=ratio / 10),
              threshold_rule="max(Q99, mean + 2.326 sd) of leave-one-out scores",
              threshold_empirical_q99=calibrate_threshold(s_full, 0.99),
              bank_src=order.clone(), coreset_ratio=float(ratio), seed=int(seed), n_train_images=int(n),
              val_scores=[float(s) for s in s_full], calibration="leave-one-out", kind="custom",
              image_size=256, backbone="wide_resnet50_2", layers=["layer2", "layer3"],
              created=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    report = dict(n_images=n, bank_rows=int(k), threshold=ck["threshold"], pixel_threshold=ck["pixel_threshold"],
                  fast_threshold=ck["fast"]["threshold"], loo_scores=s_full.tolist(),
                  seconds_features=t1 - t0, seconds_coreset=t2 - t1, seconds_calibration=t3 - t2,
                  seconds_total=t3 - t0)
    progress(1.0, "Done")
    return ck, report


def save_product(name: str, images: np.ndarray, ck: dict, report: dict, overwrite: bool = True) -> Path:
    slug = slugify(name)
    out = CUSTOM_DIR / slug
    if out.exists():
        if not overwrite:
            raise FileExistsError(out)
        shutil.rmtree(out)
    (out / "train").mkdir(parents=True)
    sources = []
    for i, im in enumerate(images):
        Image.fromarray(im).save(out / "train" / f"{i:03d}.png")
        sources.append(f"file:custom/{slug}/train/{i:03d}.png")
    ck = dict(ck, sources=sources, category=slug, display_name=name)
    torch.save(ck, out / "model.pt")
    meta = dict(display_name=name, slug=slug, created=ck["created"],
                **{k: v for k, v in report.items() if k != "loo_scores"})
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return out


def load_folder(folder) -> tuple[np.ndarray, list[str]]:
    paths = sorted(p for p in Path(folder).expanduser().iterdir() if p.suffix.lower() in IMG_EXT)
    return np.stack([preprocess_pil(Image.open(p)) for p in paths]), [p.name for p in paths]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--images", required=True, help="folder of NORMAL photos of the product")
    p.add_argument("--ratio", type=float, default=0.10)
    a = p.parse_args()
    imgs, names = load_folder(a.images)
    ck, rep = build_model(imgs, FeatureExtractor(), a.ratio, progress=lambda f, m: print(f"[{f:4.0%}] {m}"))
    out = save_product(a.name, imgs, ck, rep)
    print(f"taught '{a.name}' from {rep['n_images']} photos in {rep['seconds_total']:.1f}s -> {out}\n"
          f"threshold {rep['threshold']:.3f} (leave-one-out 99th pct), bank {rep['bank_rows']} patches")


if __name__ == "__main__":
    main()
