"""Figures for the report and slides from experiments/*.csv (one palette, one axis per chart).
  python -m src.feature_figures
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import ROOT
from src.style import AQUA, AXIS, BLUE, CRITICAL, GOOD, GRID, INK, INK2, MUTED, ORANGE, SURFACE

OUT = ROOT / "reports" / "graphs"
EXP = ROOT / "experiments"
_PALETTE = (BLUE, ORANGE, AQUA)


def cat_color(c, cats) -> str:
    """Up to three categories get the categorical hues in a fixed order; with more, every line is grey and the
    figure labels lines directly (a 4th..15th hue would not stay distinguishable)."""
    cats = list(cats)
    return _PALETTE[cats.index(c)] if len(cats) <= 3 and c in cats else MUTED


def _cats(series) -> list:
    from src.data import ALL_CATEGORIES
    seen = list(dict.fromkeys(series))
    return [c for c in ALL_CATEGORIES if c in seen] + [c for c in seen if c not in ALL_CATEGORIES]


def _xticks(ax, cats):
    ax.set_xticks(range(len(cats)), cats, rotation=35 if len(cats) > 5 else 0, ha="right" if len(cats) > 5 else "center")
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 11, "axes.titlesize": 12.5, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "legend.frameon": False})


def _save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)


def mac_results():
    p = EXP / "mac_run_transcribed.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    e2 = d[d.experiment == "E2_coreset_ratio"]
    cats = _cats(d.category)
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6), sharex=True)
    for ax, (m, lab, lo) in zip(axs, (("image_auroc", "Image AUROC", 0.95), ("pixel_auroc", "Pixel AUROC", 0.95),
                                      ("aupro", "AUPRO", 0.85))):
        mean = e2.groupby(["category", "coreset_ratio"], as_index=False)[m].mean()  # over coreset seeds
        for c, g in mean.groupby("category"):
            ax.plot(g.coreset_ratio * 100, g[m], "-o", color=cat_color(c, cats), lw=2 if len(cats) <= 3 else 1.2,
                    ms=7 if len(cats) <= 3 else 4, mec=SURFACE, mew=1.5, label=c if len(cats) <= 3 else None)
        if len(cats) > 3:
            mm = mean.groupby("coreset_ratio", as_index=False)[m].mean()
            ax.plot(mm.coreset_ratio * 100, mm[m], "-o", color=BLUE, lw=2.4, ms=7, mec=SURFACE, mew=1.5,
                    label=f"mean of {len(cats)} categories")
            lo = min(lo, float(mean[m].min()) - 0.01)
        ax.set_xscale("log")
        ax.set_xticks([1, 5, 10, 25], ["1", "5", "10", "25"])
        ax.set_ylim(lo, 1.005)
        ax.set_title(lab)
        ax.set_xlabel("memory bank (% of patches)")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper right", ncol=3, bbox_to_anchor=(0.99, 1.02))
    fig.suptitle("A 1 % memory bank keeps image and pixel AUROC within 0.01 of the 10 % bank"
                 if cats == ["bottle", "cable", "carpet"] else "Memory-bank size vs accuracy", x=0.01, ha="left",
                 fontsize=13.5, fontweight="bold")
    fig.tight_layout()
    _save(fig, "mac_coreset_vs_accuracy.png")

    e3 = d[d.experiment == "E3_train_fraction"]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for c, g in e3.groupby("category"):
        ax.plot(g.train_fraction * 100, g.image_auroc, "-o", color=cat_color(c, cats), lw=2, ms=7, mec=SURFACE, mew=1.5)
        ax.annotate(c, (100, g.image_auroc.iloc[-1]), xytext=(6, 0), textcoords="offset points", color=INK2,
                    fontsize=9.5 if len(cats) <= 5 else 7.5, va="center")
    ax.set_xscale("log")
    ax.set_xticks([10, 25, 50, 100], ["10 %", "25 %", "50 %", "100 %"])
    ax.set_ylim(min(0.9, float(e3.image_auroc.min()) - 0.01), 1.005)
    ax.set_xlabel("share of the normal training images")
    ax.set_ylabel("image AUROC")
    ax.set_title("Only cable needs more normal images (0.921 to 0.983)" if cats == ["bottle", "cable", "carpet"]
                 else "Image AUROC vs share of normal training images")
    _save(fig, "mac_data_fraction.png")

    e1 = pd.concat([d[d.model == "Autoencoder"], e2[e2.coreset_ratio == 0.10]])
    many = len(cats) > 5  # stack the three metrics so 15 categories stay readable
    fig, axs = plt.subplots(3 if many else 1, 1 if many else 3, figsize=(max(12, 0.85 * len(cats)), 9.5) if many
                            else (12, 3.6), sharey=True)
    for ax, (m, lab) in zip(axs, (("image_auroc", "Image AUROC"), ("pixel_auroc", "Pixel AUROC"), ("aupro", "AUPRO"))):
        for j, (mod, col) in enumerate((("Autoencoder", MUTED), ("PatchCore", BLUE))):
            for i, c in enumerate(cats):
                r = e1[(e1.category == c) & (e1.model == mod)]
                x = i + (j - 0.5) * 0.36
                if len(r):
                    v = float(r[m].iloc[0])
                    ax.bar(x, v, 0.34, color=col, label=mod if i == 0 else None)
                    ax.text(x, v + 0.015, f"{v:.2f}", ha="center", fontsize=7.5 if many else 9, color=INK)
                else:
                    ax.text(x, 0.04, "pending", ha="center", rotation=90, fontsize=8.5, color=INK2)
        _xticks(ax, cats)
        ax.set_ylim(0, 1.1)
        ax.set_title(lab)
        ax.axhline(0.5, color=INK2, lw=0.8, ls=":") if m == "image_auroc" else None
        ax.grid(axis="x", visible=False)
    axs[0].text(-0.45, 0.52, "chance (0.5)", fontsize=8.5, color=INK2, ha="left")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper right", ncol=2, bbox_to_anchor=(0.99, 1.02))
    title = ("PatchCore beats the autoencoder everywhere; on cable the autoencoder is below chance"
             if cats == ["bottle", "cable", "carpet"] else "PatchCore vs autoencoder per category")
    fig.suptitle(title, x=0.01, ha="left", fontsize=13.5, fontweight="bold")
    fig.tight_layout()
    _save(fig, "mac_model_comparison.png")


def fewshot():
    p = EXP / "feature_fewshot.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    used = d[d.threshold_rule == "leave-one-out (used)"]
    cats = _cats(used.category)
    fig, axs = plt.subplots(1, 2, figsize=(11.5 if len(cats) <= 3 else 14, 3.9))
    for c in sorted(cats, key=lambda c: c == "bottle"):  # bottle last and dashed: it can sit exactly on tile at 1.000
        g = used[used.category == c]
        axs[0].plot(g.k_images, g.image_auroc, "--o" if c == "bottle" else "-o", color=cat_color(c, cats), lw=2, ms=7,
                    mec=SURFACE, mew=1.5, label=c)
        if len(cats) > 3:
            axs[0].annotate(c, (g.k_images.iloc[-1], g.image_auroc.iloc[-1]), xytext=(5, 0), textcoords="offset points",
                            fontsize=8, color=INK2, va="center")
    if {"bottle", "tile"} <= set(cats) and len(cats) <= 3:
        axs[0].text(20, 0.995, "bottle and tile overlap at 1.000", ha="right", va="top", fontsize=9, color=INK2)
    axs[0].set_xticks([5, 10, 20])
    axs[0].set_ylim(min(0.88, float(used.image_auroc.min()) - 0.02), 1.01)
    axs[0].set_xlabel("normal photos used to teach")
    axs[0].set_ylabel("image AUROC (test)")
    axs[0].set_title("Detection from 5, 10 or 20 photos")
    if len(cats) <= 3:
        axs[0].legend(loc="lower right", fontsize=9)
    rules = (("leave-one-out Q99 (first version)", MUTED, "first version: 99th pct of leave-one-out"),
             ("leave-one-out (used)", BLUE, "adopted: max(99th pct, mean + 2.33 sd)"))
    w = 0.36
    for j, (rule, col, lab) in enumerate(rules):
        g = d[(d.threshold_rule == rule) & (d.k_images == 20)].set_index("category").reindex(cats)
        xs = np.arange(len(cats)) + (j - 0.5) * w
        axs[1].bar(xs, g.fpr * 100, w * 0.95, color=col, label=lab)
        for x, v in zip(xs, g.fpr * 100):
            axs[1].text(x, v + 0.5, f"{v:.0f} %", ha="center", fontsize=9, color=INK)
    _xticks(axs[1], cats)
    axs[1].set_ylim(0, max(25, float(d[d.k_images == 20].fpr.max() * 100) + 5))
    axs[1].set_ylabel("false alarms on test normals (%)")
    axs[1].set_title("False alarms with 20 photos")
    axs[1].legend(loc="upper right", fontsize=8.5)
    axs[1].grid(axis="x", visible=False)
    fig.tight_layout()
    _save(fig, "feature_fewshot.png")


def feedback():
    p = EXP / "feature_feedback.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    s = d[(d["shift"] == "strong") & (d.eval_set == "shifted test")]
    cats = _cats(s.category)
    ncol = min(len(cats), 5)
    nrow = -(-len(cats) // ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3.6 * nrow), sharey=True, squeeze=False)
    for ax in axs.flat[len(cats):]:
        ax.set_visible(False)
    axs = axs.flatten()
    for ax, c in zip(axs, cats):
        g = s[s.category == c]
        ax.plot(g.feedback_images, g.fpr * 100, "-o", color=CRITICAL, lw=2, ms=7, mec=SURFACE, mew=1.5)
        ax.plot(g.feedback_images, g.recall * 100, "-s", color=BLUE, lw=2, ms=7, mec=SURFACE, mew=1.5)
        ax.annotate("false alarms", (g.feedback_images.iloc[0], g.fpr.iloc[0] * 100), xytext=(8, 4),
                    textcoords="offset points", color=CRITICAL, fontsize=9.5)
        ax.annotate("defects caught", (g.feedback_images.iloc[-1], g.recall.iloc[-1] * 100), xytext=(-8, -14),
                    textcoords="offset points", color=BLUE, fontsize=9.5, ha="right")
        ax.set_title(c)
        ax.set_xticks(g.feedback_images)
        ax.set_xlabel("confirmed false alarms fed back")
        ax.set_ylim(-3, 105)
    for r in range(nrow):
        axs[r * ncol].set_ylabel("% of test images")
    title = ("Strong lighting change: one confirmation clears bottle's false alarms; cable needs more"
             if set(cats) == {"bottle", "cable", "tile"} else "Strong lighting change: false alarms vs confirmed feedback")
    fig.suptitle(title, x=0.01, ha="left", fontsize=13.5, fontweight="bold")
    fig.tight_layout()
    _save(fig, "feature_feedback.png")


def regions_and_speed():
    p, q = EXP / "feature_regions.csv", EXP / "feature_throughput.csv"
    if p.exists():
        d = pd.read_csv(p)
        cats = _cats(d.category)
        fig, ax = plt.subplots(figsize=(max(6.4, 0.75 * len(cats)), 3.6))
        for j, (mod, col) in enumerate((("Autoencoder", MUTED), ("PatchCore", BLUE))):
            g = d[d.model == mod].set_index("category").reindex(cats)
            xs = np.arange(len(cats)) + (j - 0.5) * 0.36
            ax.bar(xs, g.found_rate * 100, 0.34, color=col, label=mod)
            for x, v in zip(xs, g.found_rate * 100):
                if np.isfinite(v):
                    ax.text(x, v + 1.5, f"{v:.0f} %", ha="center", fontsize=9, color=INK)
        _xticks(ax, cats)
        ax.set_ylim(0, 110)
        ax.set_ylabel("ground-truth defects boxed (%)")
        ax.set_title("Defect boxes cover most real defects")
        ax.legend(loc="upper center", fontsize=9, ncol=2, bbox_to_anchor=(0.5, -0.12 if len(cats) <= 5 else -0.3))
        ax.grid(axis="x", visible=False)
        _save(fig, "feature_regions.png")
    if q.exists():
        t = pd.read_csv(q)
        t["label"] = np.where(t.model == "autoencoder", "Autoencoder", "PatchCore " + t.bank.str.split(" ").str[0])
        cats = _cats(t.category)
        order = ["Autoencoder", "PatchCore fast", "PatchCore full"]
        cols = {"Autoencoder": MUTED, "PatchCore fast": AQUA, "PatchCore full": BLUE}
        fig, ax = plt.subplots(figsize=(max(7.2, 0.9 * len(cats)), 3.6))
        for j, lab in enumerate(order):
            g = t[t.label == lab].set_index("category").reindex(cats)
            xs = np.arange(len(cats)) + (j - 1) * 0.27
            ax.bar(xs, g.latency_ms_mean, 0.25, color=cols[lab], label=lab)
            for x, v in zip(xs, g.latency_ms_mean):
                if np.isfinite(v):
                    ax.text(x, v + 6, f"{v:.0f}", ha="center", fontsize=8.5, color=INK)
        _xticks(ax, cats)
        thr = int(t.threads.iloc[0]) if "threads" in t else None
        ax.set_ylabel("ms per image" + (f" ({thr} CPU threads)" if thr else ""))
        ax.set_title("Single-image latency")
        ax.legend(loc="upper center", fontsize=9, ncol=3, bbox_to_anchor=(0.5, -0.12 if len(cats) <= 5 else -0.3))
        ax.grid(axis="x", visible=False)
        _save(fig, "feature_latency.png")


def reasons(slide: bool = False):
    """slide=True: no title, larger type, for a 16:9 slide (reports/graphs/feature_reasons_slide.png)."""
    p = EXP / "feature_reasons.csv"
    if not p.exists():
        return
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle
    from src.feature_experiments import AGREES
    d = pd.read_csv(p)
    hints = ["line", "large", "colour", "dark", "bright", "edges", "smooth", "shape"]
    names = {"line": "line-like\nmark", "large": "large-area\nchange", "colour": "colour\nchange", "dark": "dark\nspot",
             "bright": "bright\nspot", "edges": "extra\nedges", "smooth": "missing\ntexture", "shape": "shape\nchange"}
    d["row"] = d.category + " / " + d.defect_type.str.replace("_", " ")
    rows = list(dict.fromkeys(d.sort_values(["category", "defect_type"]).row))
    ct = pd.crosstab(d.row, d.hint).reindex(index=rows, columns=hints, fill_value=0)
    share = ct.div(ct.sum(1), axis=0)
    cmap = LinearSegmentedColormap.from_list("seq", [SURFACE, BLUE])
    fs = 11 if slide else 8.5
    fig, ax = plt.subplots(figsize=(6.6, 0.3 * len(rows) + 1.2) if slide else (9.6, 0.36 * len(rows) + 1.6))
    ax.imshow(share.values, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i, r in enumerate(rows):
        dt = r.split(" / ")[1].replace(" ", "_")
        ok = next((v for k, v in AGREES.items() if k in dt), set())
        for j, h in enumerate(hints):
            n = int(ct.iloc[i, j])
            if n:
                ax.text(j, i, str(n), ha="center", va="center", fontsize=fs,
                        color=SURFACE if share.iloc[i, j] > 0.55 else INK)
            if h in ok:
                ax.add_patch(Rectangle((j - 0.47, i - 0.42), 0.94, 0.84, fill=False, ec=INK2, lw=0.9, ls=(0, (2, 1.5))))
    if slide:  # narrow columns: short labels
        names = {"line": "line\nmark", "large": "large\narea", "colour": "colour\nchange", "dark": "dark\nspot",
                 "bright": "bright\nspot", "edges": "extra\nedges", "smooth": "no\ntexture", "shape": "shape\nchange"}
    ax.set_xticks(range(len(hints)), [names[h] for h in hints], fontsize=fs - (1 if slide else 0))
    ax.set_yticks(range(len(rows)), rows, fontsize=fs)
    ax.xaxis.tick_top()
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    summ = EXP / "feature_reasons_summary.csv"
    sub = ""
    if summ.exists():
        q = pd.read_csv(summ).set_index("scope")
        sub = (f"held-out agreement {q.loc['held-out', 'value']:.0%} vs {q.loc['shuffled hints (baseline)', 'value']:.0%} "
               f"for shuffled hints; dashed box = cause that names this defect kind")
    if not slide:
        ax.set_title("Possible cause given for each real defect type (count; colour = share of that row)\n" + sub,
                     fontsize=11, loc="left", pad=40)
    fig.tight_layout()
    _save(fig, "feature_reasons_slide.png" if slide else "feature_reasons.png")


def main():
    reasons()
    reasons(slide=True)
    mac_results()
    fewshot()
    feedback()
    regions_and_speed()


if __name__ == "__main__":
    main()
