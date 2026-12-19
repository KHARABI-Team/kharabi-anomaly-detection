"""Evaluation metrics: image AUROC, pixel AUROC, AUPRO, thresholded P/R/F1/FPR, bootstrap CI.

AUPRO follows Bergmann et al. (MVTec AD, IJCV 2021): per-region overlap (PRO) averaged over all
connected ground-truth components, integrated over FPR in [0, 0.3] on the *normal pixels of all test
images* and normalised by 0.3. We evaluate PRO on a dense, log-spaced FPR grid (exact thresholds are
read off the sorted normal-pixel scores), which is equivalent to the official threshold sweep up to
grid resolution.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from sklearn.metrics import roc_auc_score


def image_auroc(scores, labels) -> float:
    return float(roc_auc_score(labels, scores))


def pixel_auroc(amaps: np.ndarray, masks: np.ndarray) -> float:
    return float(roc_auc_score(masks.reshape(-1).astype(np.uint8), amaps.reshape(-1)))


def aupro(amaps: np.ndarray, masks: np.ndarray, fpr_limit: float = 0.3, n_grid: int = 400) -> float:
    masks = masks.astype(bool)
    normal_sorted = np.sort(amaps[~masks].astype(np.float32))
    n_norm = normal_sorted.size
    struct = np.ones((3, 3), dtype=int)  # 8-connectivity, as in skimage.measure.label default
    regions = []
    for i in np.where(masks.reshape(len(masks), -1).any(1))[0]:
        lab, n = ndimage.label(masks[i], structure=struct)
        for r in range(1, n + 1):
            regions.append(np.sort(amaps[i][lab == r].astype(np.float32)))
    if not regions:
        return float("nan")
    fpr_grid = np.concatenate([[0.0], np.geomspace(1e-6, fpr_limit, n_grid)])
    # threshold giving exactly the requested FPR on normal pixels
    idx = np.clip(np.ceil((1.0 - fpr_grid) * n_norm).astype(int) - 1, 0, n_norm - 1)
    thr = normal_sorted[idx]
    fpr = 1.0 - np.searchsorted(normal_sorted, thr, side="right") / n_norm
    pro = np.mean([1.0 - np.searchsorted(r, thr, side="right") / len(r) for r in regions], axis=0)
    order = np.argsort(fpr)
    fpr, pro = fpr[order], pro[order]
    keep = fpr <= fpr_limit + 1e-12
    fpr, pro = fpr[keep], pro[keep]
    area = np.trapezoid(pro, fpr)
    # if the grid stops short of fpr_limit, extend flat (conservative)
    area += pro[-1] * max(0.0, fpr_limit - fpr[-1])
    return float(area / fpr_limit)


def threshold_metrics(scores, labels, thr: float) -> dict:
    pred = np.asarray(scores) > thr
    labels = np.asarray(labels).astype(bool)
    tp = int((pred & labels).sum()); fp = int((pred & ~labels).sum())
    fn = int((~pred & labels).sum()); tn = int((~pred & ~labels).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if prec == prec and rec == rec and (prec + rec) > 0 else float("nan")
    fpr = fp / (fp + tn) if fp + tn else float("nan")
    return dict(precision=prec, recall=rec, f1=f1, fpr=fpr, tp=tp, fp=fp, fn=fn, tn=tn)


def calibrate_threshold(val_scores, quantile: float = 0.99) -> float:
    """Threshold from NORMAL validation images only (never from test labels)."""
    return float(np.quantile(np.asarray(val_scores), quantile))


def bootstrap_auroc_ci(scores, labels, n_boot: int = 2000, seed: int = 0):
    rng = np.random.default_rng(seed)
    scores, labels = np.asarray(scores), np.asarray(labels)
    n, vals = len(labels), []
    for _ in range(n_boot):
        ix = rng.integers(0, n, n)
        if labels[ix].min() == labels[ix].max():
            continue
        vals.append(roc_auc_score(labels[ix], scores[ix]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def evaluate_maps(amaps, scores, labels, masks, threshold) -> dict:
    """Full metric set on the locked test set. amaps: [N,H,W]; masks: [N,H,W] {0,1}."""
    out = dict(
        image_auroc=image_auroc(scores, labels),
        pixel_auroc=pixel_auroc(amaps, masks),
        aupro=aupro(amaps, masks),
        threshold=float(threshold),
    )
    out["image_auroc_ci_lo"], out["image_auroc_ci_hi"] = bootstrap_auroc_ci(scores, labels)
    out.update(threshold_metrics(scores, labels, threshold))
    return out
