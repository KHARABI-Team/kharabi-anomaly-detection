"""Data utilities for KHARABI: fixed manifests, cached preprocessing, test set loading.

Everything that touches the dataset goes through this module so that the autoencoder and
PatchCore are always trained/validated/tested on *identical* images.

Split protocol (guide section 3):
  * train  = 80 % of <category>/train/good   (fit AE weights / build PatchCore memory bank)
  * val    = 20 % of <category>/train/good   (checkpoint selection, threshold calibration)
  * test   = official <category>/test        (touched only for the final evaluation)
The shuffled `train` list is stored in order, so "nested subsets" for the training-data-fraction
study are simply prefixes of that list (10 % subset is contained in 25 %, 50 %, 100 %).
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_SIZE = 256
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp"}
ALL_CATEGORIES = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut", "pill", "screw",
                  "tile", "toothbrush", "transistor", "wood", "zipper"]  # the 15 MVTec AD categories


def _categories() -> list[str]:
    """KHARABI_CATEGORIES: a comma list, or "all" = every MVTec AD category whose folder is in the data root."""
    v = os.environ.get("KHARABI_CATEGORIES", "bottle,cable,carpet").strip()
    if v.lower() == "all":
        root = Path(os.environ.get("KHARABI_DATA_ROOT", Path(__file__).resolve().parents[1] / "datasets" / "MVTecAD"))
        return [c for c in ALL_CATEGORIES if (root / c / "train" / "good").is_dir()]
    return [c.strip() for c in v.split(",") if c.strip()]


CATEGORIES = _categories()
SEED = 42

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_DIR = ROOT / "experiments" / "manifests"
CACHE_DIR = ROOT / "artifacts" / "cache"


def get_image_paths(folder) -> list[Path]:
    folder = Path(folder)
    paths = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXT]
    if not paths:
        raise RuntimeError(f"No images found in {folder}")
    return sorted(paths)


def preprocess_pil(img: Image.Image, size: int = IMAGE_SIZE) -> np.ndarray:
    """PIL image -> uint8 [H, W, 3] array. Identical to torchvision Resize(antialias)+RGB."""
    return np.asarray(img.convert("RGB").resize((size, size), Image.BILINEAR), dtype=np.uint8)


def to_float_tensor(batch_uint8: np.ndarray):
    """uint8 [N,H,W,3] -> float32 torch [N,3,H,W] in [0,1]."""
    import torch

    return torch.from_numpy(batch_uint8).permute(0, 3, 1, 2).float().div_(255.0)


# --------------------------------------------------------------------------- manifests
def make_manifest(data_root, category, seed: int = SEED, val_frac: float = 0.20) -> dict:
    """Create (or load) the fixed train/val manifest for one category."""
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    out = MANIFEST_DIR / f"{category}.json"
    if out.exists():
        return json.loads(out.read_text())
    data_root = Path(data_root)
    paths = get_image_paths(data_root / category / "train" / "good")
    order = list(paths)
    random.Random(seed).shuffle(order)
    val_size = max(1, int(val_frac * len(order)))
    rel = lambda p: str(Path(p).relative_to(data_root))  # noqa: E731
    manifest = {
        "category": category,
        "seed": seed,
        "image_size": IMAGE_SIZE,
        "n_total_normal": len(order),
        "val": [rel(p) for p in order[:val_size]],
        "train": [rel(p) for p in order[val_size:]],  # order matters: prefixes = nested subsets
    }
    out.write_text(json.dumps(manifest, indent=1))
    return manifest


def nested_subset(train_list: list, fraction: float) -> list:
    """Prefix of the (already shuffled) train list -> nested subsets by construction."""
    n = max(1, int(round(fraction * len(train_list))))
    return train_list[:n]


# --------------------------------------------------------------------------- arrays
def _load_stack(data_root: Path, rel_paths) -> np.ndarray:
    return np.stack([preprocess_pil(Image.open(data_root / p)) for p in rel_paths])


def list_test(data_root, category):
    """Return [(image_path, mask_path|None, label, defect_type)] for the official test split."""
    root = Path(data_root) / category
    items = []
    for sub in sorted((root / "test").iterdir()):
        if not sub.is_dir():
            continue
        for p in get_image_paths(sub):
            if sub.name == "good":
                items.append((p, None, 0, "good"))
            else:
                m = root / "ground_truth" / sub.name / f"{p.stem}_mask.png"
                if not m.exists():
                    raise FileNotFoundError(f"missing mask for {p}")
                items.append((p, m, 1, sub.name))
    return items


def load_category(data_root, category, use_cache: bool = True) -> dict:
    """Load preprocessed arrays for a category (cached as .npz).

    Returns dict with uint8 arrays: train, val [N,256,256,3]; test [M,256,256,3];
    test_masks [M,256,256] (0/1), test_labels [M], test_types [M], test_paths [M].
    """
    data_root = Path(data_root)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"{category}.npz"
    manifest = make_manifest(data_root, category)
    if use_cache and cache.exists():
        z = np.load(cache, allow_pickle=True)
        d = {k: z[k] for k in z.files}
        d["manifest"] = manifest
        return d
    train = _load_stack(data_root, manifest["train"])
    val = _load_stack(data_root, manifest["val"])
    items = list_test(data_root, category)
    test = np.stack([preprocess_pil(Image.open(p)) for p, _, _, _ in items])
    masks = np.zeros((len(items), IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    for i, (_, m, _, _) in enumerate(items):
        if m is not None:
            mk = Image.open(m).convert("L").resize((IMAGE_SIZE, IMAGE_SIZE), Image.NEAREST)
            masks[i] = (np.asarray(mk) > 0).astype(np.uint8)
    labels = np.array([it[2] for it in items], dtype=np.int64)
    # sanity: every anomalous test image must keep a non-empty mask after resizing
    empty = int(((masks.reshape(len(masks), -1).sum(1) == 0) & (labels == 1)).sum())
    if empty:
        print(f"[data] WARNING {category}: {empty} anomalous masks became empty after resize")
    np.savez_compressed(
        cache, train=train, val=val, test=test, test_masks=masks, test_labels=labels,
        test_types=np.array([it[3] for it in items]), test_paths=np.array([str(it[0]) for it in items]),
    )
    d = dict(train=train, val=val, test=test, test_masks=masks, test_labels=labels,
             test_types=np.array([it[3] for it in items]), test_paths=np.array([str(it[0]) for it in items]))
    d["manifest"] = manifest
    return d
