"""Train the convolutional autoencoder on normal images only (guide 5.3).

  python -m src.train_ae --category bottle --epochs 30

Adam, lr 1e-3, batch 16, L1 loss; checkpoint = best normal-validation loss; threshold = 99th
percentile of normal-validation image scores. The official test set is NOT touched here.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.autoencoder import ConvAutoencoder, NormalImageDataset, ae_maps_and_scores
from src.data import ROOT, SEED, load_category
from src.evaluate import calibrate_threshold


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_autoencoder(category, data_root="datasets/MVTecAD", epochs=30, lr=1e-3, batch_size=16,
                      seed=SEED, out_dir=None, verbose=True):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = load_category(data_root, category)
    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(NormalImageDataset(d["train"]), batch_size=batch_size, shuffle=True,
                              num_workers=0, generator=g)
    val_loader = DataLoader(NormalImageDataset(d["val"]), batch_size=batch_size, shuffle=False, num_workers=0)

    model = ConvAutoencoder().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_val, best_state, best_epoch, history = float("inf"), None, -1, []
    t0 = time.time()
    for epoch in range(epochs):
        model.train()
        tr = 0.0
        for images in train_loader:
            images = images.to(device)
            optimizer.zero_grad()
            loss = F.l1_loss(model(images), images)
            loss.backward()
            optimizer.step()
            tr += loss.item()
        tr /= len(train_loader)
        model.eval()
        va = 0.0
        with torch.no_grad():
            for images in val_loader:
                images = images.to(device)
                va += F.l1_loss(model(images), images).item()
        va /= len(val_loader)
        history.append(dict(epoch=epoch + 1, train_loss=tr, val_loss=va))
        if verbose:
            print(f"[{category}] epoch {epoch + 1:02d}/{epochs} train {tr:.5f} val {va:.5f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
        if va < best_val:
            best_val, best_state, best_epoch = va, copy.deepcopy(model.state_dict()), epoch + 1
    if best_state is None:
        raise RuntimeError("No checkpoint was produced")
    model.load_state_dict(best_state)
    _, val_scores = ae_maps_and_scores(model, d["val"], device)
    threshold = calibrate_threshold(val_scores, 0.99)

    out_dir = out_dir or (ROOT / "artifacts" / "models")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"ae_{category}.pth")
    torch.save({
        "state_dict": best_state, "category": category, "image_size": 256, "threshold": threshold,
        "best_val_loss": best_val, "best_epoch": best_epoch, "score_top_fraction": 0.01,
        "seed": seed, "epochs": epochs, "lr": lr, "batch_size": batch_size,
        "val_scores": val_scores.tolist(),
    }, path)
    json.dump(history, open(os.path.join(out_dir, f"ae_{category}_history.json"), "w"))
    from src.calibration import upgrade_ae  # pixel threshold for defect boxes in the app
    upgrade_ae(path, data_root, log=lambda x: None)
    if verbose:
        print(f"[{category}] best val loss {best_val:.5f} @ epoch {best_epoch} | threshold {threshold:.5f} "
              f"| train time {time.time() - t0:.0f}s | saved {path}")
    return dict(path=path, history=history, threshold=threshold, best_epoch=best_epoch,
                train_seconds=time.time() - t0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--category", default="bottle")
    p.add_argument("--data-root", default="datasets/MVTecAD")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--seed", type=int, default=SEED)
    a = p.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    train_autoencoder(a.category, a.data_root, a.epochs, seed=a.seed)


if __name__ == "__main__":
    main()
