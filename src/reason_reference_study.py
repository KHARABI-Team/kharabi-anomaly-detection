"""Which reference should 'why is it an anomaly?' compare a region with? (report section 8.6)
Compares four references on the tuning half (even-numbered defect images) and the held-out half:
  patch       the closest normal patch (kept)
  same_place  the same position on the training image that patch came from
  aligned     the region's core pixels vs the same pixels of that training image
  ring        the pixels just outside the region in the inspected image
  python -m src.reason_reference_study --categories bottle,cable,tile   -> experiments/reason_reference_study.csv
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy import ndimage

from src.data import CATEGORIES, ROOT, load_category
from src.engine import Engine
from src.feature_experiments import DATA, _agrees
from src.reasons import _stats, describe


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--categories", default=",".join(CATEGORIES))
    cats = p.parse_args().categories.split(",")
    eng, rows = Engine(), []
    for c in cats:
        d = load_category(DATA, c)
        for n, i in enumerate(np.flatnonzero(d["test_labels"])):
            img, gt = d["test"][i], d["test_masks"][i] > 0
            r = eng.inspect(img, f"patchcore:{c}", explain=True)
            if not r.is_anomaly:
                continue
            ring = ndimage.binary_dilation(gt, iterations=12) & ~ndimage.binary_dilation(gt, iterations=3)
            (lg, _), (lr, _) = _stats(img, gt), _stats(img, ring if ring.sum() >= 20 else ~gt)
            for ref in ("patch", "same_place", "aligned", "ring"):
                x = describe(img, r, reference=ref)[0]
                rows.append(dict(category=c, defect_type=d["test_types"][i], split="dev" if n % 2 == 0 else "held-out",
                                 ref=ref, hint=x.hint_key, agrees=_agrees(d["test_types"][i], x.hint_key),
                                 dL=x.d_lightness, dL_gt=float(lg[0] - lr[0]), dE=x.d_colour, edges=x.d_edges_pct,
                                 elong=x.elongation, core=x.core_pct))
        print(c, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "experiments" / "reason_reference_study.csv", index=False)
    for sp in ("dev", "held-out"):
        s = df[df.split == sp]
        st = s[s.dL_gt.abs() >= 8]
        print(sp, pd.DataFrame({"agree": s.groupby("ref").agrees.apply(lambda v: v.dropna().mean()),
                                "dL_sign": st.groupby("ref").apply(lambda g: (np.sign(g.dL) == np.sign(g.dL_gt)).mean())
                                }).round(3), sep="\n")


if __name__ == "__main__":
    main()
