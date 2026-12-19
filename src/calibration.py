"""One-time calibration / upgrade of saved models so that the inspection system can draw defect boxes,
offer the fast 1 % memory bank, and explain each region with its nearest normal patch.

Adds to a PatchCore model file (bank and image threshold untouched):
  pixel_threshold      99th pct of the per-image anomaly-map maximum over normal validation images
  fast                 {rows, threshold, pixel_threshold}: the first 10 % of the 10 % coreset bank, which is
                       exactly the 1 % coreset (greedy prefix), with thresholds recalibrated on validation
  bank_src, sources    for every bank row, the training image and patch it came from
Adds to an autoencoder file: pixel_threshold (same rule, on the smoothed error map).

  python -m src.upgrade_models            # all models in artifacts/models
"""
from __future__ import annotations

import os
from datetime import datetime, timezone

import numpy as np
import torch

from src.data import load_category
from src.evaluate import calibrate_threshold
from src.patchcore import MemoryBank, blur_maps, embed_images, score_features

Q = 0.99


def pixel_quantile(maps: np.ndarray, q: float = Q) -> float:
    return float(np.quantile(maps.reshape(len(maps), -1).max(1), q))


def calibrate_bank(rows: torch.Tensor, val_feats: torch.Tensor) -> dict:
    maps, scores = score_features(MemoryBank(rows), val_feats)
    return dict(threshold=calibrate_threshold(scores, Q), pixel_threshold=pixel_quantile(maps),
                val_scores=[float(s) for s in scores])


@torch.inference_mode()
def recover_bank_src(bank: torch.Tensor, flat: torch.Tensor, proj_dim: int = 128, chunk: int = 2048):
    """Locate each bank row among the training patches (bank rows are copies of training patches).
    Nearest neighbour in a 128-d random projection, then the residual is checked in full space."""
    g = torch.Generator().manual_seed(0)
    P = torch.randn(flat.shape[1], proj_dim, generator=g) / np.sqrt(proj_dim)
    zt = flat @ P
    ztn = (zt * zt).sum(1)
    src = torch.empty(bank.shape[0], dtype=torch.long)
    for s in range(0, bank.shape[0], chunk):
        zb = bank[s:s + chunk] @ P
        d2 = torch.addmm(ztn.unsqueeze(0), zb, zt.T, beta=1.0, alpha=-2.0)
        src[s:s + chunk] = d2.argmin(1)
    resid = (bank - flat[src]).norm(dim=1)
    return src, float(resid.max()), float(bank.norm(dim=1).mean())


def _atomic_save(obj, path):
    tmp = str(path) + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def upgrade_patchcore(path, extractor, data_root, log=print) -> dict:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if all(k in ck for k in ("pixel_threshold", "fast", "bank_src", "sources")):
        return dict(model=str(path), status="already up to date")
    cat = ck["category"]
    d = load_category(data_root, cat)
    fval = embed_images(extractor, d["val"])
    full = calibrate_bank(ck["bank"], fval)
    out = dict(model=str(path), stored_threshold=float(ck["threshold"]), recomputed_threshold=full["threshold"])
    ck["pixel_threshold"] = full["pixel_threshold"]
    rows = max(1, ck["bank"].shape[0] // 10)
    fast = calibrate_bank(ck["bank"][:rows], fval)
    ck["fast"] = dict(rows=int(rows), threshold=fast["threshold"], pixel_threshold=fast["pixel_threshold"],
                      coreset_ratio=float(ck.get("coreset_ratio", 0.1)) / 10)
    if "bank_src" not in ck:
        ftr = embed_images(extractor, d["train"])
        flat = ftr.reshape(-1, ftr.shape[-1])
        src, resid, norm = recover_bank_src(ck["bank"], flat)
        ck["bank_src"], ck["sources"] = src, [f"mvtec:{p}" for p in d["manifest"]["train"]]
        ck["bank_src_residual"] = resid
        out.update(bank_src_max_residual=resid, mean_feature_norm=norm)
        del ftr, flat
    ck.setdefault("kind", "mvtec")
    ck.setdefault("created", datetime.now(timezone.utc).isoformat(timespec="seconds"))
    _atomic_save(ck, path)
    out.update(status="upgraded", pixel_threshold=ck["pixel_threshold"], fast_rows=rows,
               fast_threshold=ck["fast"]["threshold"])
    log(out)
    return out


def upgrade_ae(path, data_root, log=print) -> dict:
    from src.autoencoder import ae_maps_and_scores, load_ae
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if "pixel_threshold" in ck:
        return dict(model=str(path), status="already up to date")
    model, _ = load_ae(path)
    d = load_category(data_root, ck["category"])
    maps, _ = ae_maps_and_scores(model, d["val"])
    ck["pixel_threshold"] = pixel_quantile(blur_maps(maps))
    _atomic_save(ck, path)
    out = dict(model=str(path), status="upgraded", pixel_threshold=ck["pixel_threshold"])
    log(out)
    return out
