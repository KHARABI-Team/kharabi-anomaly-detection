"""The report figures must render for any number of categories (1 to all 15). Synthetic numbers only."""
import numpy as np
import pandas as pd

from src.data import ALL_CATEGORIES


def _synthetic(cats, rng):
    exp, few, fb, reg, thr = [], [], [], [], []
    for c in cats:
        exp.append(dict(category=c, model="Autoencoder", experiment="E1_ae", seed=42, coreset_ratio=np.nan,
                        train_fraction=1.0, image_auroc=rng.uniform(.4, .9), pixel_auroc=rng.uniform(.5, .9),
                        aupro=rng.uniform(.2, .7), recall=.5, fpr=.05, threshold=.1))
        for r in (0.01, 0.05, 0.10, 0.25):
            for s in (42, 43, 44):
                exp.append(dict(category=c, model="PatchCore", experiment="E2_coreset_ratio", seed=s, coreset_ratio=r,
                                train_fraction=1.0, image_auroc=rng.uniform(.9, 1), pixel_auroc=rng.uniform(.95, 1),
                                aupro=rng.uniform(.85, .95), recall=.9, fpr=.03, threshold=20.0))
        for f in (0.1, 0.25, 0.5, 1.0):
            exp.append(dict(category=c, model="PatchCore", experiment="E3_train_fraction", seed=42, coreset_ratio=0.1,
                            train_fraction=f, image_auroc=rng.uniform(.9, 1), pixel_auroc=rng.uniform(.95, 1),
                            aupro=rng.uniform(.85, .95), recall=.9, fpr=.03, threshold=20.0))
        for k in (5, 10, 20):
            for rule in ("leave-one-out (used)", "leave-one-out Q99 (first version)"):
                few.append(dict(category=c, k_images=k, threshold_rule=rule, image_auroc=rng.uniform(.85, 1),
                                fpr=rng.uniform(0, .2)))
        for k in (0, 1, 3, 5):
            fb.append(dict(category=c, shift="strong", eval_set="shifted test", feedback_images=k,
                           fpr=rng.uniform(0, 1), recall=rng.uniform(.8, 1)))
        for m in ("PatchCore", "Autoencoder"):
            reg.append(dict(category=c, model=m, found_rate=rng.uniform(.3, 1)))
        for model, bank in (("patchcore", "full (10 %)"), ("patchcore", "fast (1 %)"), ("autoencoder", "full")):
            thr.append(dict(category=c, model=model, bank=bank, latency_ms_mean=rng.uniform(30, 300), threads=8))
    return exp, few, fb, reg, thr


def test_feature_figures_any_category_count(tmp_path, monkeypatch):
    from src import feature_figures as ff
    rng = np.random.default_rng(0)
    for cats in (ALL_CATEGORIES[:1], ["bottle", "cable", "carpet"], ALL_CATEGORIES):
        exp, few, fb, reg, thr = _synthetic(cats, rng)
        d = tmp_path / str(len(cats))
        (d / "exp").mkdir(parents=True)
        pd.DataFrame(exp).to_csv(d / "exp" / "mac_run_transcribed.csv", index=False)
        pd.DataFrame(few).to_csv(d / "exp" / "feature_fewshot.csv", index=False)
        pd.DataFrame(fb).to_csv(d / "exp" / "feature_feedback.csv", index=False)
        pd.DataFrame(reg).to_csv(d / "exp" / "feature_regions.csv", index=False)
        pd.DataFrame(thr).to_csv(d / "exp" / "feature_throughput.csv", index=False)
        monkeypatch.setattr(ff, "EXP", d / "exp")
        monkeypatch.setattr(ff, "OUT", d / "graphs")
        ff.main()
        made = {p.name for p in (d / "graphs").glob("*.png")}
        assert {"mac_coreset_vs_accuracy.png", "mac_model_comparison.png", "feature_fewshot.png",
                "feature_feedback.png", "feature_regions.png", "feature_latency.png"} <= made
    assert ff.cat_color("cable", ["bottle", "cable"]) != ff.cat_color("bottle", ["bottle", "cable"])
    assert ff.cat_color("cable", ALL_CATEGORIES) == ff.MUTED


def test_benchmark_figures_all_categories(tmp_path, monkeypatch):
    from src import visualization as viz
    exp, *_ = _synthetic(ALL_CATEGORIES, np.random.default_rng(1))
    df = pd.DataFrame(exp)
    df = df[~((df.model == "Autoencoder") & df.category.isin(ALL_CATEGORIES[::2]))]  # WITH_AE=0 for some categories
    lat = pd.DataFrame([dict(category=c, model="PatchCore", coreset_ratio=r, lat_mean_ms=100 + 400 * r, bank_mb=360 * r)
                        for c in ALL_CATEGORIES for r in (0.01, 0.05, 0.10, 0.25)])
    monkeypatch.setattr(viz, "G", tmp_path / "g")
    monkeypatch.setattr(viz, "T", tmp_path / "t")
    (tmp_path / "t").mkdir()
    viz.summary_table(df)
    viz.model_comparison(df)
    viz.ratio_plots(df, lat)
    viz.fraction_plot(df)
    t = pd.read_csv(tmp_path / "t" / "main_results.csv")
    assert len(t) >= len(ALL_CATEGORIES) and (t.iloc[:, 0] == "mean").any()
    assert len(list((tmp_path / "g").glob("*.png"))) >= 3
