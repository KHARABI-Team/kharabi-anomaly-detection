"""Model registry: finds every saved model (MVTec categories and taught products) and resolves the
image files behind memory-bank patches. Nothing here loads weights."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from src.data import ALL_CATEGORIES, CATEGORIES, ROOT

MODELS_DIR = ROOT / "artifacts" / "models"
CUSTOM_DIR = MODELS_DIR / "custom"
FEEDBACK_DIR = MODELS_DIR / "feedback"


def data_root() -> Path:
    return Path(os.environ.get("KHARABI_DATA_ROOT", ROOT / "datasets" / "MVTecAD"))


@dataclass(frozen=True)
class ModelInfo:
    model_id: str  # "patchcore:bottle" | "autoencoder:bottle" | "patchcore:custom/pen"
    product: str   # "bottle" | "custom/pen"
    family: str    # "PatchCore" | "Autoencoder"
    kind: str      # "mvtec" | "custom"
    path: Path
    display_name: str

    @property
    def key(self) -> str:
        return model_key(self.model_id)


def model_key(model_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "__", model_id)


def slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")
    return s[:40] or "product"


def list_models() -> list[ModelInfo]:
    out = []
    order = {c: i for i, c in enumerate(CATEGORIES + [c for c in ALL_CATEGORIES if c not in CATEGORIES])}
    for p in sorted(MODELS_DIR.glob("pc_*.pt"), key=lambda p: (order.get(p.stem[3:], 99), p.stem)):
        c = p.stem[3:]
        out.append(ModelInfo(f"patchcore:{c}", c, "PatchCore", "mvtec", p, c))
    for p in sorted(MODELS_DIR.glob("ae_*.pth"), key=lambda p: (order.get(p.stem[3:], 99), p.stem)):
        c = p.stem[3:]
        out.append(ModelInfo(f"autoencoder:{c}", c, "Autoencoder", "mvtec", p, c))
    for meta in sorted(CUSTOM_DIR.glob("*/meta.json")):
        try:
            m = json.loads(meta.read_text())
        except Exception:
            continue
        slug = meta.parent.name
        if (meta.parent / "model.pt").exists():
            out.append(ModelInfo(f"patchcore:custom/{slug}", f"custom/{slug}", "PatchCore", "custom",
                                 meta.parent / "model.pt", m.get("display_name", slug) + " (taught)"))
    return out


def products() -> dict[str, str]:
    """product key -> display name, MVTec categories first."""
    d = {}
    for m in list_models():
        d.setdefault(m.product, m.display_name)
    return d


def models_for(product: str) -> list[ModelInfo]:
    return [m for m in list_models() if m.product == product]


def get(model_id: str) -> ModelInfo:
    for m in list_models():
        if m.model_id == model_id:
            return m
    raise KeyError(model_id)


def resolve_source(ref: str) -> Path | None:
    """'mvtec:bottle/train/good/105.png' -> <data root>/bottle/...; 'file:custom/pen/train/000.png' ->
    artifacts/models/custom/...; None when the file is not on this machine."""
    if ref.startswith("mvtec:"):
        p = data_root() / ref[6:]
    elif ref.startswith("file:"):
        p = MODELS_DIR / ref[5:]
    else:
        p = Path(ref)
    return p if p.exists() else None
