"""Result graphs and qualitative figures (guide section 10). Palette: validated reference categorical
slots (blue / orange / aqua), recessive grid, direct end-labels plus legends, 2px lines, >=8px markers."""
import json
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import ALL_CATEGORIES, ROOT, load_category
from src.predict_ae import overlay_heatmap

SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e3e2de"
BLUE, ORANGE, AQUA, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#898781"
G = ROOT / "reports" / "graphs"; T = ROOT / "reports" / "tables"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
                     "axes.titleweight": "bold", "axes.titlesize": 11, "legend.frameon": False})
METRICS = [("image_auroc", "Image AUROC"), ("pixel_auroc", "Pixel AUROC"), ("aupro", "AUPRO (FPR<=0.3)")]


def cats_in(df) -> list[str]:
    """Categories present in the results, in MVTec AD order (works for 1 to 15)."""
    present = set(df.category)
    return [c for c in ALL_CATEGORIES if c in present] + sorted(present - set(ALL_CATEGORIES))


def cat_colors(cats) -> dict:
    """Up to 3 categories: the validated categorical slots. More: one quiet grey each (see _spaghetti)."""
    return dict(zip(cats, [BLUE, ORANGE, AQUA])) if len(cats) <= 3 else {c: MUTED for c in cats}


def _save(fig, name):
    G.mkdir(parents=True, exist_ok=True); fig.savefig(G / name, dpi=160, bbox_inches="tight"); plt.close(fig)


def _grid(n, w=3.2, h=2.7, ncols=5):
    ncols = min(n, ncols); nrows = math.ceil(n / ncols)
    fig, axs = plt.subplots(nrows, ncols, figsize=(w * ncols, h * nrows), squeeze=False)
    for ax in axs.flat[n:]:
        ax.axis("off")
    return fig, axs.flat


def loss_curves(cats):
    cats = [c for c in cats if (ROOT / f"artifacts/models/ae_{c}_history.json").exists()]
    if not cats:
        return
    fig, axs = _grid(len(cats), 3.6 if len(cats) <= 3 else 3.2)
    for ax, c in zip(axs, cats):
        h = pd.DataFrame(json.load(open(ROOT / f"artifacts/models/ae_{c}_history.json")))
        ax.plot(h.epoch, h.train_loss, color=BLUE, lw=2, label="train"); ax.plot(h.epoch, h.val_loss, color=ORANGE, lw=2, label="validation (normal)")
        be = h.val_loss.idxmin(); ax.plot(h.epoch[be], h.val_loss[be], "o", color=ORANGE, ms=8, mec=SURF, mew=2)
        ax.set_title(c); ax.set_xlabel("epoch"); ax.set_yscale("log")
    axs[0].set_ylabel("L1 reconstruction loss"); axs[0].legend(fontsize=8)
    fig.suptitle("Autoencoder training: loss vs epoch (dot = selected checkpoint)", y=1.02, fontweight="bold")
    fig.tight_layout(); _save(fig, "ae_loss_curves.png")


def _main_rows(df):
    return df[(df.model == "Autoencoder") | ((df.model == "PatchCore") & (df.experiment == "E2_coreset_ratio")
                                            & (df.coreset_ratio == 0.10) & (df.seed == 42))]


def summary_table(df):
    """One row per category (+ mean): AE vs PatchCore-10 % on the locked test set -> reports/tables/main_results.csv"""
    d = _main_rows(df); rows = []
    for c in cats_in(d):
        r = dict(category=c)
        for mod, tag in (("Autoencoder", "ae"), ("PatchCore", "pc")):
            x = d[(d.category == c) & (d.model == mod)]
            for m in ("image_auroc", "pixel_auroc", "aupro", "recall", "fpr"):
                r[f"{tag}_{m}"] = float(x[m].iloc[0]) if len(x) and m in x else np.nan
        rows.append(r)
    t = pd.DataFrame(rows)
    if len(t) > 1:
        t = pd.concat([t, pd.DataFrame([dict(category="mean", **t.drop(columns="category").mean().to_dict())])])
    T.mkdir(parents=True, exist_ok=True); t.round(4).to_csv(T / "main_results.csv", index=False)
    return t


def model_comparison(df):
    d = _main_rows(df); cats = cats_in(d); n = len(cats)
    few = n <= 3
    groups = cats + ([] if few else ["mean"])
    if few:
        fig, axs = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    else:
        fig, axs = plt.subplots(3, 1, figsize=(max(12, 0.85 * len(groups)), 9.6), sharex=True)
    for ax, (m, lab) in zip(axs, METRICS):
        for k, mod, col in [(-0.2, "Autoencoder", MUTED), (0.2, "PatchCore", BLUE)]:
            v = [float(d[(d.category == c) & (d.model == mod)][m].iloc[0]) if len(d[(d.category == c) & (d.model == mod)]) else np.nan
                 for c in cats]
            if not few:
                v = v + [float(np.nanmean(v))]
            xs = np.arange(len(groups)) + k
            ax.bar(xs, v, 0.36, color=col, label=mod if m == "image_auroc" else None)
            for i, (x, y) in enumerate(zip(xs, v)):
                if np.isnan(y):
                    ax.text(x, 0.03, "n/a", ha="center", fontsize=7.5, color=INK2, rotation=90)
                elif few or groups[i] == "mean":
                    ax.text(x, y + 0.01, f"{y:.3f}", ha="center", fontsize=8.5, color=INK)
        if m == "image_auroc":
            ax.axhline(0.5, color=INK2, lw=0.8, ls=":")
        ax.set_xticks(range(len(groups))); ax.set_xticklabels(groups, rotation=0 if few else 35, ha="center" if few else "right")
        ax.set_title(lab, loc="left"); ax.set_ylim(0, 1.08); ax.grid(axis="x", visible=False)
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper right", ncol=2, bbox_to_anchor=(0.99, 1.02))
    fig.suptitle(f"Autoencoder vs PatchCore (10 % coreset) on the locked test set, {n} categories", x=0.01, ha="left",
                 y=1.03, fontweight="bold")
    fig.tight_layout(); _save(fig, "model_comparison.png")


def _spaghetti(ax, d, xcol, m, cats, colors, xscale_ticks, xlabels):
    """<= 3 categories: one coloured line each with end labels. More: grey line per category, the mean in blue,
    and the weakest category at the first x named."""
    piv = d.pivot_table(index=xcol, columns="category", values=m).reindex(columns=cats)
    xs = piv.index.values * 100
    for c in cats:
        if c not in piv:
            continue
        few = len(cats) <= 3
        ax.plot(xs, piv[c].values, "-o" if few else "-", color=colors[c], lw=2 if few else 1.1, ms=7, mec=SURF, mew=1.5,
                alpha=1 if few else 0.55, label=c if few else None)
        if few:
            ax.text(xs[-1] * 1.06, piv[c].values[-1], c, color=INK2, fontsize=9, va="center")
    if len(cats) > 3:
        ax.plot(xs, piv.mean(axis=1).values, "-o", color=BLUE, lw=2.5, ms=7, mec=SURF, mew=1.5, label=f"mean of {len(cats)}")
        worst = piv.iloc[0].idxmin()
        ax.annotate(worst, (xs[0], piv.iloc[0][worst]), xytext=(6, -4), textcoords="offset points", fontsize=8.5, color=INK2)
    ax.set_xscale("log"); ax.set_xticks(xscale_ticks); ax.set_xticklabels(xlabels)


def ratio_plots(df, lat):
    d = df[(df.experiment == "E2_coreset_ratio") & (df.seed == 42)]
    cats = cats_in(d); colors = cat_colors(cats)
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, (m, lab) in zip(axs, METRICS):
        _spaghetti(ax, d, "coreset_ratio", m, cats, colors, [1, 5, 10, 25], ["1%", "5%", "10%", "25%"])
        ax.set_xlabel("coreset ratio"); ax.set_title(lab)
    axs[0].legend(loc="lower right", fontsize=8)
    fig.suptitle(f"Experiment 2: memory-bank compression vs accuracy ({len(cats)} categories)", y=1.03, fontweight="bold")
    _save(fig, "coreset_vs_accuracy.png")
    if lat is not None and len(lat):
        p = lat[lat.model == "PatchCore"].copy()
        lc = cats_in(p); lcol = cat_colors(lc)
        fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
        for ax, m, t in zip(axs, ["lat_mean_ms", "bank_mb"], ["Latency per image (ms, CPU)", "Memory bank size (MB)"]):
            _spaghetti(ax, p, "coreset_ratio", m, lc, lcol, [1, 5, 10, 25], ["1%", "5%", "10%", "25%"])
            ax.set_xlabel("coreset ratio"); ax.set_title(t)
        axs[0].legend(fontsize=8); _save(fig, "coreset_vs_cost.png")


def fraction_plot(df):
    d = df[df.experiment == "E3_train_fraction"]
    cats = cats_in(d); colors = cat_colors(cats)
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, (m, lab) in zip(axs, METRICS):
        _spaghetti(ax, d, "train_fraction", m, cats, colors, [10, 25, 50, 100], ["10%", "25%", "50%", "100%"])
        ax.set_xlabel("training data fraction"); ax.set_title(lab)
    axs[0].legend(loc="lower right", fontsize=8)
    fig.suptitle(f"Experiment 3: amount of normal training data (PatchCore, 10 % coreset, {len(cats)} categories)", y=1.03,
                 fontweight="bold"); _save(fig, "data_fraction.png")


def _norm_overlay(img, amap, lo, hi): return overlay_heatmap(img, amap.astype(np.float32), lo, hi)


def qualitative(df):
    """Per category: success, false positive, false negative, hard (smallest defect) - AE vs PatchCore."""
    sel_rows = []
    for c in cats_in(_main_rows(df)):
        if not ((ROOT / f"artifacts/predictions/patchcore_{c}.npz").exists() and (ROOT / f"artifacts/predictions/ae_{c}.npz").exists()):
            print(f"qualitative: skip {c} (predictions missing)"); continue
        if not len(df[(df.category == c) & (df.model == "Autoencoder")]):
            continue
        d = load_category("datasets/MVTecAD", c); y = d["test_labels"]; masks = d["test_masks"]
        pc = np.load(ROOT / f"artifacts/predictions/patchcore_{c}.npz"); ae = np.load(ROOT / f"artifacts/predictions/ae_{c}.npz")
        thr_pc = float(df[(df.category == c) & (df.model == "PatchCore") & (df.experiment == "E2_coreset_ratio") & (df.coreset_ratio == 0.10) & (df.seed == 42)].threshold.iloc[0])
        thr_ae = float(df[(df.category == c) & (df.model == "Autoencoder")].threshold.iloc[0])
        s = pc["scores"]; area = masks.reshape(len(y), -1).sum(1)
        anom = np.where(y == 1)[0]; norm = np.where(y == 0)[0]
        pcm = pc["maps"].astype(np.float32); aem = ae["maps"].astype(np.float32)
        # success: anomalous image above threshold with best pixel-level hit (peak inside mask), highest margin
        hit = np.array([masks[i][np.unravel_index(pcm[i].argmax(), pcm[i].shape)] for i in anom], dtype=bool)
        cand = anom[hit & (s[anom] > thr_pc)]; tp = cand[np.argmax(s[cand])] if len(cand) else anom[np.argmax(s[anom])]
        fp = norm[np.argmax(s[norm])]; fn = anom[np.argmin(s[anom])]; hard = anom[np.argmin(area[anom])]
        picks = [("success (TP)", tp), ("false positive", fp), ("false negative (lowest-scoring defect)", fn), ("hard: smallest defect", hard)]
        lo_p, hi_p = np.percentile(pcm, 1), np.percentile(pcm, 99.9); lo_a, hi_a = np.percentile(aem, 1), np.percentile(aem, 99.9)
        fig, axs = plt.subplots(len(picks), 4, figsize=(10, 2.5 * len(picks)))
        for r, (lab, i) in enumerate(picks):
            ims = [d["test"][i], np.stack([masks[i] * 255] * 3, -1).astype(np.uint8), _norm_overlay(d["test"][i], aem[i], lo_a, hi_a), _norm_overlay(d["test"][i], pcm[i], lo_p, hi_p)]
            tt = [f"{lab}\n{d['test_types'][i]}", "ground truth", f"AE score {ae['scores'][i]:.3f}\n(thr {thr_ae:.3f})", f"PatchCore score {s[i]:.2f}\n(thr {thr_pc:.2f})"]
            for k in range(4): axs[r, k].imshow(ims[k]); axs[r, k].axis("off"); axs[r, k].set_title(tt[k], fontsize=8)
            sel_rows.append(dict(category=c, case=lab, file=str(d["test_paths"][i]).split("MVTecAD/")[-1], defect=d["test_types"][i], defect_px=int(area[i]),
                                 pc_score=float(s[i]), pc_thr=thr_pc, ae_score=float(ae["scores"][i]), ae_thr=thr_ae))
        fig.suptitle(f"{c}: colours normalised per model over the whole {c} test set (comparable within a column)", fontsize=9, y=1.0)
        _save(fig, f"qualitative_{c}.png")
    pd.DataFrame(sel_rows).to_csv(T / "failure_analysis_cases.csv", index=False)


def make_all():
    T.mkdir(parents=True, exist_ok=True); df = pd.read_csv(ROOT / "experiments/results.csv")
    lat = pd.read_csv(ROOT / "experiments/latency.csv") if (ROOT / "experiments/latency.csv").exists() else None
    cats = cats_in(df)
    summary_table(df); loss_curves(cats); model_comparison(df); ratio_plots(df, lat); fraction_plot(df); qualitative(df)
    print(f"figures for {len(cats)} categories: {', '.join(cats)}")

if __name__ == "__main__":
    make_all()
