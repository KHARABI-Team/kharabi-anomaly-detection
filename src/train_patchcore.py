"""Build + evaluate PatchCore for one category (experiments 1-3 of the guide).

  python -m src.train_patchcore --category bottle

For efficiency, features of train/val/test are extracted ONCE and cached in RAM; the greedy coreset is
computed once at the largest ratio and its prefixes give the smaller ratios (identical to separate runs with
the same seed). Every measured row is appended to experiments/results_raw.jsonl (resumable).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from src.data import ROOT, SEED, load_category, nested_subset
from src.evaluate import calibrate_threshold, evaluate_maps
from src.patchcore import (FEAT_DIM, FeatureExtractor, MemoryBank, embed_images, greedy_coreset,
                           score_features, score_features_only)

RAW = ROOT / "experiments" / "results_raw.jsonl"
RATIOS = (0.01, 0.05, 0.10, 0.25)
FRACTIONS = (0.10, 0.25, 0.50, 1.00)
MAIN_RATIO = 0.10  # the saved "deployment" model and the Exp-1 comparison use a 10 % coreset


def _done_keys() -> set:
    if not RAW.exists():
        return set()
    return {json.loads(l)["key"] for l in RAW.read_text().splitlines() if l.strip()}


def _append(row: dict):
    RAW.parent.mkdir(parents=True, exist_ok=True)
    with open(RAW, "a") as f:
        f.write(json.dumps(row) + "\n")


def _evaluate_bank(bank, fval, fte, d, quantile=0.99):
    val_scores = score_features_only(bank, fval)
    thr = calibrate_threshold(val_scores, quantile)
    maps, scores = score_features(bank, fte)
    m = evaluate_maps(maps, scores, d["test_labels"], d["test_masks"], thr)
    return m, maps, scores, val_scores


def run_patchcore_category(category, data_root="datasets/MVTecAD", ratios=RATIOS, fractions=FRACTIONS,
                           seed=SEED, extra_seeds=(), save_dir=None):
    torch.set_num_threads(max(1, torch.get_num_threads()))
    done = _done_keys()
    d = load_category(data_root, category)
    ex = FeatureExtractor()
    t0 = time.time()
    ftr = embed_images(ex, d["train"])
    fval = embed_images(ex, d["val"])
    fte = embed_images(ex, d["test"])
    t_feat = time.time() - t0
    n_img, h, w, D = ftr.shape
    flat = ftr.reshape(-1, D)
    N = flat.shape[0]
    print(f"[{category}] features: train {tuple(ftr.shape)} val {tuple(fval.shape)} test {tuple(fte.shape)} "
          f"in {t_feat:.0f}s | N patches = {N}", flush=True)
    save_dir = Path(save_dir or ROOT / "artifacts")
    (save_dir / "models").mkdir(parents=True, exist_ok=True)
    (save_dir / "predictions").mkdir(parents=True, exist_ok=True)

    common = dict(category=category, model="PatchCore", seed=seed, n_test=len(d["test_labels"]),
                  n_test_anomalous=int(d["test_labels"].sum()), feat_seconds=t_feat,
                  backbone="wide_resnet50_2(timm-racm ImageNet)", layers="layer2+layer3", input_size=256)

    # ---------------- Experiment 2 (and Exp 1 at MAIN_RATIO): coreset ratio, 100 % of training data
    need = [r for r in ratios if f"{category}|ratio|{r}|{seed}" not in done]
    if need or f"{category}|save" not in done:
        k_max = int(max(ratios) * N)
        t = time.time()
        order = greedy_coreset(flat, k_max, seed)
        t_core_max = time.time() - t
        print(f"[{category}] greedy coreset {k_max} picks in {t_core_max:.0f}s", flush=True)
        for r in ratios:
            key = f"{category}|ratio|{r}|{seed}"
            if key in done and not (r == MAIN_RATIO and f"{category}|save" not in done):
                continue
            k = int(r * N)
            bank = MemoryBank(flat[order[:k]])
            t = time.time()
            m, maps, scores, val_scores = _evaluate_bank(bank, fval, fte, d)
            t_eval = time.time() - t
            row = dict(common, key=key, experiment="E2_coreset_ratio", coreset_ratio=r, train_fraction=1.0,
                       n_train_images=n_img, n_patches=N, bank_size=bank.size, bank_mb=bank.nbytes / 2**20,
                       coreset_seconds_est=t_core_max * k / k_max, eval_seconds=t_eval, **m)
            if key not in done:
                _append(row)
            print(f"[{category}] ratio {r:.2f}: bank {bank.size:6d} | imgAUROC {m['image_auroc']:.4f} "
                  f"pixAUROC {m['pixel_auroc']:.4f} AUPRO {m['aupro']:.4f} | eval {t_eval:.0f}s", flush=True)
            if r == MAIN_RATIO and f"{category}|save" not in done:
                torch.save(dict(bank=bank.bank, threshold=m["threshold"], category=category, coreset_ratio=r,
                                seed=seed, val_scores=val_scores.tolist(), n_train_images=n_img,
                                image_size=256, backbone="wide_resnet50_2", layers=["layer2", "layer3"],
                                bank_src=order[:k].clone(), kind="mvtec",
                                sources=[f"mvtec:{p}" for p in d["manifest"]["train"]]),
                           save_dir / "models" / f"pc_{category}.pt")
                from src.calibration import upgrade_patchcore  # pixel threshold + fast (1 %) thresholds
                upgrade_patchcore(save_dir / "models" / f"pc_{category}.pt", ex, data_root, log=lambda x: None)
                np.savez_compressed(save_dir / "predictions" / f"patchcore_{category}.npz",
                                    maps=maps.astype(np.float16), scores=scores)
                _append(dict(key=f"{category}|save"))
    # ---------------- Experiment 3: training-data fraction at MAIN_RATIO (nested subsets)
    for f in fractions:
        key = f"{category}|fraction|{f}|{seed}"
        if key in done:
            continue
        n_sub = len(nested_subset(d["manifest"]["train"], f))
        flat_sub = ftr[:n_sub].reshape(-1, D)  # prefix of the shuffled list -> nested by construction
        n_p = flat_sub.shape[0]
        t = time.time()
        order = greedy_coreset(flat_sub, int(MAIN_RATIO * n_p), seed)
        t_core = time.time() - t
        bank = MemoryBank(flat_sub[order])
        m, _, _, _ = _evaluate_bank(bank, fval, fte, d)
        row = dict(common, key=key, experiment="E3_train_fraction", coreset_ratio=MAIN_RATIO, train_fraction=f,
                   n_train_images=n_sub, n_patches=n_p, bank_size=bank.size, bank_mb=bank.nbytes / 2**20,
                   coreset_seconds_est=t_core, **m)
        _append(row)
        print(f"[{category}] fraction {f:.2f} ({n_sub} imgs): imgAUROC {m['image_auroc']:.4f} "
              f"pixAUROC {m['pixel_auroc']:.4f} AUPRO {m['aupro']:.4f}", flush=True)
    # ---------------- optional seed variability at MAIN_RATIO
    for s in extra_seeds:
        key = f"{category}|ratio|{MAIN_RATIO}|{s}"
        if key in done:
            continue
        order = greedy_coreset(flat, int(MAIN_RATIO * N), s)
        bank = MemoryBank(flat[order])
        m, _, _, _ = _evaluate_bank(bank, fval, fte, d)
        _append(dict(common, seed=s, key=key, experiment="E2b_seed_variability", coreset_ratio=MAIN_RATIO,
                     train_fraction=1.0, n_train_images=n_img, n_patches=N, bank_size=bank.size,
                     bank_mb=bank.nbytes / 2**20, **m))
        print(f"[{category}] seed {s}: imgAUROC {m['image_auroc']:.4f} pixAUROC {m['pixel_auroc']:.4f} "
              f"AUPRO {m['aupro']:.4f}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--category", default="bottle")
    p.add_argument("--data-root", default="datasets/MVTecAD")
    p.add_argument("--extra-seeds", type=int, nargs="*", default=[])
    a = p.parse_args()
    run_patchcore_category(a.category, a.data_root, extra_seeds=tuple(a.extra_seeds))


if __name__ == "__main__":
    main()
