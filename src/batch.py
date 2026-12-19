"""Batch inspection (feature F5): a folder, a zip or a list of images -> results table, CSV and PDF report.
  python -m src.batch --model patchcore:bottle --input datasets/MVTecAD/bottle/test/broken_large --pdf report.pdf
"""
from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.data import IMG_EXT, preprocess_pil
from src.render import annotate

MAX_FILES = 1000


def read_zip(data: bytes) -> list[tuple[str, np.ndarray]]:
    out = []
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for n in sorted(z.namelist()):
            if n.startswith("__MACOSX") or Path(n).name.startswith(".") or Path(n).suffix.lower() not in IMG_EXT:
                continue
            out.append((n, preprocess_pil(Image.open(io.BytesIO(z.read(n))))))
            if len(out) >= MAX_FILES:
                break
    return out


def read_folder(folder) -> list[tuple[str, np.ndarray]]:
    folder = Path(folder).expanduser()
    paths = sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXT)[:MAX_FILES]
    return [(str(p.relative_to(folder)), preprocess_pil(Image.open(p))) for p in paths]


def run_batch(engine, items, model_id, fast=False, use_feedback=True, rules=None, progress=lambda i, n: None, explain=True,
              thumb_size=256):
    """Returns (rows, flagged{name: annotated}, results)."""
    from src.regions import SeverityRules
    rules = rules or SeverityRules()
    rows, flagged, results = [], {}, []
    for i, (name, img) in enumerate(items):
        r = engine.inspect(img, model_id, fast=fast, use_feedback=use_feedback, explain=explain, rules=rules)
        rows.append(dict(filename=name, **r.summary()))
        results.append(r)
        if r.is_anomaly:
            flagged[name] = annotate(img, r, size=thumb_size, banner=False)
        progress(i + 1, len(items))
    return rows, flagged, results


def main():
    from src.engine import Engine
    from src.report_pdf import build_batch_report
    from src.history import new_batch_id
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="e.g. patchcore:bottle, autoencoder:cable, patchcore:custom/pen")
    p.add_argument("--input", required=True, help="folder (searched recursively) or .zip")
    p.add_argument("--fast", action="store_true", help="1 %% memory bank")
    p.add_argument("--csv", default=None)
    p.add_argument("--pdf", default=None)
    p.add_argument("--operator", default="")
    a = p.parse_args()
    src = Path(a.input).expanduser()
    items = read_zip(src.read_bytes()) if src.suffix.lower() == ".zip" else read_folder(src)
    eng = Engine()
    rows, flagged, _ = run_batch(eng, items, a.model, fast=a.fast,
                                 progress=lambda i, n: print(f"\r{i}/{n}", end="", flush=True))
    print()
    df = pd.DataFrame(rows)
    print(df[["filename", "score", "margin", "decision", "severity", "n_regions"]].to_string(index=False))
    bid = new_batch_id()
    if a.csv:
        df.to_csv(a.csv, index=False)
    if a.pdf:
        m = eng.model(a.model)
        build_batch_report(a.pdf, rows, flagged, dict(batch_id=bid, product=m.info.display_name, model=a.model,
                                                      mode=rows[0]["mode"] if rows else "-", operator=a.operator))
        print("PDF:", a.pdf)


if __name__ == "__main__":
    main()
