"""Measured evaluation of the inspection-system features (report section 8).

  python -m src.feature_experiments throughput|regions|fewshot|feedback|all [--categories bottle,cable]

throughput  single-image latency: PatchCore full vs fast (1 %) bank vs autoencoder, and the live loop incl. drawing
regions     defect boxes vs ground-truth regions; severity by defect type; where explanations come from
fewshot     'Teach a new product' with K = 5/10/20 normal photos and the leave-one-out threshold
feedback    operator feedback under a simulated lighting change (k = 0/1/3/5 confirmed false alarms)
reasons     'why is it an anomaly?': possible cause per defect type, and the measured facts checked against the
            ground-truth defect masks
All results -> experiments/feature_*.csv. Test images are used only for evaluation, never for fitting.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import torch

from src.data import CATEGORIES, ROOT, SEED, load_category
from src.evaluate import aupro, image_auroc, pixel_auroc, threshold_metrics
from src.patchcore import FeatureExtractor, MemoryBank, embed_images, score_features
from src.regions import SeverityRules, box_hits, extract_regions, fallback_region, severity

DATA = "datasets/MVTecAD"
OUT = ROOT / "experiments"
SHIFTS = {"mild": 1.0, "strong": 2.0}


def _ck(cat):
    return torch.load(ROOT / f"artifacts/models/pc_{cat}.pt", map_location="cpu", weights_only=True)


def lighting_shift(imgs: np.ndarray, level: float) -> np.ndarray:
    """Dimmer, warmer light: per-channel gain (1-0.15a) * [1, 1-0.05a, 1-0.15a]; a=1 mild, a=2 strong."""
    g = (1 - 0.15 * level) * np.array([1.0, 1 - 0.05 * level, 1 - 0.15 * level])
    return np.clip(imgs.astype(np.float32) * g, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------------------------------- throughput
def throughput(cats, n_warm=5, n_iter=30):
    from src.engine import Engine
    from src.render import annotate
    eng, rows = Engine(), []
    for c in cats:
        d = load_category(DATA, c)
        imgs = d["test"][np.linspace(0, len(d["test"]) - 1, n_iter).astype(int)]
        for mid, fast in ((f"patchcore:{c}", False), (f"patchcore:{c}", True), (f"autoencoder:{c}", False)):
            for i in range(n_warm):
                eng.inspect(imgs[i], mid, fast=fast)
            ms, t0 = [], time.perf_counter()
            for im in imgs:
                r = eng.inspect(im, mid, fast=fast, explain=False)
                ms.append((r.ms["total"], r.ms["features"], r.ms["search"]))
            t_inf = time.perf_counter() - t0
            t0 = time.perf_counter()
            for im in imgs:  # the live loop: inspect + draw the annotated frame
                annotate(im, eng.inspect(im, mid, fast=fast, explain=False), size=512)
            t_live = time.perf_counter() - t0
            a = np.array(ms)
            rows.append(dict(category=c, model=mid.split(":")[0], bank="fast (1 %)" if fast else "full (10 %)",
                             bank_rows=r.bank_rows, latency_ms_mean=a[:, 0].mean(), latency_ms_median=np.median(a[:, 0]),
                             features_ms=a[:, 1].mean(), search_ms=a[:, 2].mean(),
                             images_per_s=n_iter / t_inf, live_fps_with_drawing=n_iter / t_live,
                             threads=torch.get_num_threads()))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "feature_throughput.csv", index=False)


# ------------------------------------------------------------------------------------------- regions
def regions(cats):
    from src.autoencoder import ae_maps_and_scores, load_ae
    from src.patchcore import blur_maps
    rules, ex = SeverityRules(), FeatureExtractor()
    rows, sev_rows, expl_rows = [], [], []
    for c in cats:
        d = load_category(DATA, c)
        ck = _ck(c)
        bank = MemoryBank(ck["bank"])
        fte = embed_images(ex, d["test"])
        dist, idx = bank.search(fte)
        maps, _ = score_features(bank, fte)
        scores = dist.flatten(1).max(1).values.numpy()
        ae, aeck = load_ae(ROOT / f"artifacts/models/ae_{c}.pth")
        ae_maps, ae_scores = ae_maps_and_scores(ae, d["test"])
        ae_maps = blur_maps(ae_maps)
        for model, M, S, T, P in (("PatchCore", maps, scores, float(ck["threshold"]), float(ck["pixel_threshold"])),
                                  ("Autoencoder", ae_maps, ae_scores, float(aeck["threshold"]), float(aeck["pixel_threshold"]))):
            found = n_gt = tboxes = nboxes = 0
            normal_boxes, flagged_normals, n_normal = 0, 0, 0
            for i in range(len(S)):
                anom = S[i] > T
                regs = (extract_regions(M[i], P) or [fallback_region(M[i])]) if anom else []
                area = sum(r.area_pct for r in regs)
                if d["test_labels"][i]:
                    f, g, tb, nb = box_hits(regs, d["test_masks"][i])
                    found, n_gt, tboxes, nboxes = found + f, n_gt + g, tboxes + tb, nboxes + nb
                    sev_rows.append(dict(category=c, model=model, defect_type=d["test_types"][i],
                                         severity=severity(anom, S[i] / T, area, rules), area_pct=area,
                                         margin=S[i] / T))
                else:
                    n_normal += 1
                    flagged_normals += int(anom)
                    normal_boxes += len(regs)
                if model == "PatchCore" and anom and d["test_labels"][i]:
                    src = ck["bank_src"]
                    for r in regs[:1]:
                        gy0, gy1, gx0, gx1 = r.y0 // 8, (r.y1 - 1) // 8 + 1, r.x0 // 8, (r.x1 - 1) // 8 + 1
                        sub = dist[i, gy0:gy1, gx0:gx1]
                        k = int(sub.argmax())
                        gy, gx = gy0 + k // sub.shape[1], gx0 + k % sub.shape[1]
                        s = int(src[int(idx[i, gy, gx])])
                        sy, sx = divmod(s % 1024, 32)
                        expl_rows.append(dict(category=c, cell_offset=max(abs(sy - gy), abs(sx - gx)),
                                              ratio=float(dist[i, gy, gx]) / T))
            rows.append(dict(category=c, model=model, gt_regions=n_gt, gt_regions_found=found,
                             found_rate=found / max(n_gt, 1), boxes_on_defects=nboxes,
                             box_precision=tboxes / max(nboxes, 1), normal_images=n_normal,
                             normals_flagged=flagged_normals, boxes_per_normal_image=normal_boxes / max(n_normal, 1)))
            print(rows[-1], flush=True)
        del fte, dist, idx, maps
    pd.DataFrame(rows).to_csv(OUT / "feature_regions.csv", index=False)
    pd.DataFrame(sev_rows).to_csv(OUT / "feature_severity.csv", index=False)
    pd.DataFrame(expl_rows).to_csv(OUT / "feature_explanations.csv", index=False)


# ------------------------------------------------------------------------------------------- few-shot teach
def fewshot(cats, ks=(5, 10, 20)):
    from src.teach import build_model
    ex, rows = FeatureExtractor(), []
    for c in cats:
        d = load_category(DATA, c)
        fte = embed_images(ex, d["test"])
        fval = embed_images(ex, d["val"])
        labels, masks = d["test_labels"], d["test_masks"]
        for k in ks:
            ck, rep = build_model(d["train"][:k], ex, 0.10)  # prefix of the fixed shuffled list = nested
            bank = MemoryBank(ck["bank"])
            maps, scores = score_features(bank, fte)
            _, vs = score_features(bank, fval)
            for name, thr in (("leave-one-out (used)", ck["threshold"]),
                              ("leave-one-out Q99 (first version)", ck["threshold_empirical_q99"]),
                              ("validation split (reference)", float(np.quantile(vs, 0.99)))):
                tm = threshold_metrics(scores, labels, thr)
                rows.append(dict(category=c, k_images=k, threshold_rule=name, threshold=thr,
                                 image_auroc=image_auroc(scores, labels), pixel_auroc=pixel_auroc(maps, masks),
                                 aupro=aupro(maps, masks), recall=tm["recall"], fpr=tm["fpr"], precision=tm["precision"],
                                 teach_seconds=rep["seconds_total"], bank_rows=rep["bank_rows"],
                                 val_fpr_at_threshold=float((vs > thr).mean())))
                print({kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in rows[-1].items()}, flush=True)
        del fte, fval
        pd.DataFrame(rows).to_csv(OUT / "feature_fewshot.csv", index=False)  # after each category


# ------------------------------------------------------------------------------------------- feedback
def _metrics(bank, feats, labels, masks, thr, with_maps):
    if with_maps:
        maps, scores = score_features(bank, feats)
        px = pixel_auroc(maps, masks)
    else:
        scores = bank.search(feats)[0].flatten(1).max(1).values.numpy()
        px = float("nan")
    tm = threshold_metrics(scores, labels, thr)
    return dict(image_auroc=image_auroc(scores, labels), pixel_auroc=px, fpr=tm["fpr"], recall=tm["recall"],
                false_alarms=tm["fp"], escapes=tm["fn"])


def feedback(cats, ks=(1, 3, 5)):
    from src.feedback import FeedbackStore
    ex, rows = FeatureExtractor(), []
    for c in cats:
        d = load_category(DATA, c)
        ck = _ck(c)
        thr, ratio = float(ck["threshold"]), float(ck.get("coreset_ratio", 0.1))
        k_rows = int(np.ceil(ratio * 1024))
        labels, masks = d["test_labels"], d["test_masks"]
        fte0 = embed_images(ex, d["test"])
        for lvl, a in SHIFTS.items():
            fte = embed_images(ex, lighting_shift(d["test"], a))
            fval = embed_images(ex, lighting_shift(d["val"], a))
            bank = MemoryBank(ck["bank"].clone())
            added, order = 0, list(range(len(fval)))
            base = dict(category=c, shift=lvl, threshold=thr)
            rows.append(dict(base, feedback_images=0, rows_added=0, eval_set="shifted test",
                             **_metrics(bank, fte, labels, masks, thr, True)))
            print(rows[-1], flush=True)
            for k in ks:
                while added < k and order:
                    i = order.pop(0)
                    s = float(bank.search(fval[i])[0].max())
                    if s <= thr:
                        continue  # the operator only sees flagged parts
                    picks = FeedbackStore.select(fval[i].reshape(-1, fval.shape[-1]), bank, k_rows)
                    bank.add(fval[i].reshape(-1, fval.shape[-1])[picks])
                    added += 1
                if added < k:
                    break
                rows.append(dict(base, feedback_images=added, rows_added=added * k_rows, eval_set="shifted test",
                                 **_metrics(bank, fte, labels, masks, thr, k == ks[-1])))
                print(rows[-1], flush=True)
            rows.append(dict(base, feedback_images=added, rows_added=added * k_rows, eval_set="original test",
                             **_metrics(bank, fte0, labels, masks, thr, False)))
            print(rows[-1], flush=True)
            del fte, fval
        rows.append(dict(category=c, shift="none", threshold=thr, feedback_images=0, rows_added=0,
                         eval_set="original test", **_metrics(MemoryBank(ck["bank"]), fte0, labels, masks, thr, False)))
        del fte0
        pd.DataFrame(rows).to_csv(OUT / "feature_feedback.csv", index=False)  # after each category


# ------------------------------------------------------------------------------------------- reasons
# Keyword agreement: a possible cause "agrees" with a defect type when the hint names that kind of defect.
# Author-defined from the MVTec AD defect names and the hint texts in src/reasons.py; deliberately lenient.
AGREES = {
    "broken": {"large", "shape", "edges"}, "contamination": {"dark", "bright", "colour"}, "crack": {"line", "edges"},
    "cut": {"line", "dark", "edges"}, "missing": {"large", "smooth", "dark"}, "bent": {"shape", "line"},
    "poke": {"dark", "shape"}, "cable_swap": {"colour"}, "glue": {"colour", "bright", "smooth"},
    "gray_stroke": {"colour", "dark", "line"}, "oil": {"colour", "dark", "bright"}, "rough": {"edges", "smooth"},
}


def _agrees(defect_type: str, hint: str):
    for k, ok in AGREES.items():
        if k in defect_type:
            return hint in ok
    return None  # e.g. 'combined' or a defect type not in the table


def reasons(cats):
    from scipy import ndimage
    from src.engine import Engine
    from src.reasons import _elongation, _stats
    from src.regions import box_hits
    eng, rows = Engine(), []
    for c in cats:
        d = load_category(DATA, c)
        for n, i in enumerate(np.flatnonzero(d["test_labels"])):
            img, gt = d["test"][i], d["test_masks"][i] > 0
            r = eng.inspect(img, f"patchcore:{c}", explain=True)
            if not r.is_anomaly or not r.reasons:
                continue
            x = r.reasons[0]
            on_defect = box_hits(r.regions[:1], d["test_masks"][i])[2] == 1
            ring = ndimage.binary_dilation(gt, iterations=12) & ~ndimage.binary_dilation(gt, iterations=3)
            (lg, _), (lr, _) = _stats(img, gt), _stats(img, ring if ring.sum() >= 20 else ~gt)
            # rule thresholds were tuned on the even-numbered defect images ('dev'); odd ones are held out
            rows.append(dict(category=c, defect_type=d["test_types"][i], split="dev" if n % 2 == 0 else "held-out",
                             hint=x.hint_key, region_on_defect=on_defect,
                             agrees=_agrees(d["test_types"][i], x.hint_key), d_lightness=x.d_lightness,
                             d_lightness_gt=float(lg[0] - lr[0]), elongation=x.elongation,
                             elongation_gt=_elongation(gt), reference=x.reference, margin=r.margin))
        print(c, len(rows), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "feature_reasons.csv", index=False)
    print("hint distribution per defect type:\n", pd.crosstab([df.category, df.defect_type], df.hint))
    reasons_summary(df)


def reasons_summary(df):
    rng = np.random.default_rng(SEED)
    known = df[df.agrees.notna()]
    shuffled = [np.mean([_agrees(t, h) for t, h in zip(known.defect_type, rng.permutation(known.hint.values))])
                for _ in range(200)]  # same hint frequencies, assigned at random
    summ = [dict(measure="keyword agreement", scope=s, images=int(g.agrees.notna().sum()), value=float(g.agrees.dropna().mean()))
            for s, g in (("all", df), ("dev", df[df.split == "dev"]), ("held-out", df[df.split == "held-out"]),
                         ("region on the defect", df[df.region_on_defect]))]
    summ.append(dict(measure="keyword agreement", scope="shuffled hints (baseline)", images=int(len(known)),
                     value=float(np.mean(shuffled))))
    strong = df[df.d_lightness_gt.abs() >= 8]
    summ.append(dict(measure="darker/brighter matches the ground-truth mask", scope="defects with |dL_gt| >= 8",
                     images=int(len(strong)), value=float((np.sign(strong.d_lightness) == np.sign(strong.d_lightness_gt)).mean())))
    out = pd.DataFrame(summ)
    out.to_csv(OUT / "feature_reasons_summary.csv", index=False)
    print(out.round(3).to_string(index=False))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["throughput", "regions", "fewshot", "feedback", "reasons", "all", "quality"])
    p.add_argument("--categories", default=",".join(CATEGORIES))
    a = p.parse_args()
    cats = a.categories.split(",")
    torch.manual_seed(SEED)
    plan = {"all": ["throughput", "regions", "fewshot", "feedback", "reasons"], "quality": ["fewshot", "feedback"]}
    for w in plan.get(a.what, [a.what]):
        t = time.time()
        globals()[w](cats)
        print(f"== {w} done in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
