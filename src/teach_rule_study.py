"""Choose the teach-mode threshold rule on NORMAL VALIDATION images only (no test images, no defects).
  python -m src.teach_rule_study
"""
# Pre-stated criterion: mean validation false-alarm rate over (category, K) closest to the 1 % target;
# ties broken by the smaller worst-case rate.
import numpy as np, torch
from src.data import load_category
from src.patchcore import FeatureExtractor, MemoryBank, embed_images, greedy_coreset
from src.teach import loo_scores
ex = FeatureExtractor(); out = []
for c in ["bottle", "cable", "tile"]:
    d = load_category("datasets/MVTecAD", c)
    ftr = embed_images(ex, d["train"][:20]); fval = embed_images(ex, d["val"])
    for k in (5, 10, 20):
        f = ftr[:k]; flat = f.reshape(-1, 1024); order = greedy_coreset(flat, int(0.1 * len(flat)), 42)
        bank = flat[order]; s, _ = loo_scores(f, bank, order // 1024)
        vs = MemoryBank(bank).search(fval)[0].flatten(1).max(1).values.numpy()
        rules = {"empirical Q99": np.quantile(s, 0.99), "gaussian mu+2.33sd": s.mean() + 2.326 * s.std(ddof=1),
                 "max(both)": max(np.quantile(s, 0.99), s.mean() + 2.326 * s.std(ddof=1))}
        for name, t in rules.items():
            out.append((c, k, name, float(t), float((vs > t).mean())))
import pandas as pd
df = pd.DataFrame(out, columns=["category", "k", "rule", "threshold", "val_fpr"])
print(df.pivot_table(index=["category", "k"], columns="rule", values="val_fpr").round(3).to_string())
print(df.groupby("rule").val_fpr.agg(["mean", "max"]).round(4).to_string())
df.to_csv("experiments/teach_threshold_rule_study.csv", index=False)
