"""Autoencoder evaluation on the locked test set, latency benchmark, and result aggregation.
  python -m src.run_experiments eval-ae | latency | aggregate
"""
import json, sys, time
import numpy as np, pandas as pd, torch
from src.autoencoder import ae_maps_and_scores, load_ae
from src.data import ROOT, CATEGORIES, load_category, SEED
from src.evaluate import evaluate_maps
from src.patchcore import PatchCoreInspector, FeatureExtractor, MemoryBank, patch_scores_to_maps
from src.train_patchcore import RAW, _append, _done_keys, RATIOS
from src.predict_ae import AEInspector

DATA = "datasets/MVTecAD"


def eval_ae():
    done = _done_keys()
    for c in CATEGORIES:
        key = f"{c}|ae|{SEED}"
        if key in done: continue
        if not (ROOT / f"artifacts/models/ae_{c}.pth").exists():
            print(f"skip {c}: no autoencoder model"); continue
        d = load_category(DATA, c)
        model, ck = load_ae(ROOT / f"artifacts/models/ae_{c}.pth")
        maps, scores = ae_maps_and_scores(model, d["test"])
        m = evaluate_maps(maps, scores, d["test_labels"], d["test_masks"], ck["threshold"])
        hist = json.load(open(ROOT / f"artifacts/models/ae_{c}_history.json"))
        np.savez_compressed(ROOT / f"artifacts/predictions/ae_{c}.npz", maps=maps.astype(np.float16), scores=scores)
        nparams = sum(p.numel() for p in model.parameters())
        _append(dict(key=key, category=c, model="Autoencoder", experiment="E1_ae", seed=SEED, coreset_ratio=None,
                     train_fraction=1.0, n_train_images=len(d["train"]), n_test=len(d["test_labels"]),
                     n_test_anomalous=int(d["test_labels"].sum()), best_epoch=ck["best_epoch"],
                     best_val_loss=ck["best_val_loss"], model_mb=nparams * 4 / 2**20, **m))
        print(c, {k: round(v, 4) for k, v in m.items() if k in ("image_auroc", "pixel_auroc", "aupro", "f1", "fpr")})


def _vmhwm_mb():
    try:
        for l in open("/proc/self/status"):
            if l.startswith("VmHWM"): return int(l.split()[1]) / 1024
    except FileNotFoundError:  # macOS / Windows: no /proc
        import resource, sys
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / 2**20 if sys.platform == "darwin" else r / 1024


def _reset_peak():
    try: open("/proc/self/clear_refs", "w").write("5")
    except Exception: pass


def latency(n_warm=5, n_iter=30):
    """Single-image end-to-end latency (uint8 256x256 array -> score + anomaly map), batch 1, CPU,
    all cores. Excludes image decoding/resizing and visualisation. Warm-up discarded."""
    torch.set_num_threads(torch.get_num_threads())
    from src.patchcore import nn_backend
    if nn_backend() == "faiss":
        import faiss; faiss.omp_set_num_threads(torch.get_num_threads())
    ex = FeatureExtractor(); rows = []
    for c in CATEGORIES:
        d = load_category(DATA, c); imgs = d["test"][np.linspace(0, len(d["test"]) - 1, n_iter).astype(int)]
        # autoencoder
        if (ROOT / f"artifacts/models/ae_{c}.pth").exists():
            ae = AEInspector(ROOT / f"artifacts/models/ae_{c}.pth"); _reset_peak()
            for i in range(n_warm): ae.predict(imgs[i])
            ts = [ae.predict(im)["ms_total"] for im in imgs]
            rows.append(dict(category=c, model="Autoencoder", coreset_ratio=None, lat_mean_ms=np.mean(ts),
                             lat_median_ms=np.median(ts), lat_std_ms=np.std(ts), peak_rss_mb=_vmhwm_mb()))
        # patchcore: rebuild coreset banks from the saved 10 % model's source features for each ratio
        ftr = torch.cat([ex(torch.from_numpy(d["train"][i:i+8]).permute(0,3,1,2).float()/255) for i in range(0, len(d["train"]), 8)])
        flat = ftr.reshape(-1, ftr.shape[-1])
        from src.patchcore import greedy_coreset
        order = greedy_coreset(flat, int(max(RATIOS) * len(flat)), SEED)
        for r in RATIOS:
            bank = MemoryBank(flat[order[: int(r * len(flat))]]); _reset_peak()
            insp = PatchCoreInspector.__new__(PatchCoreInspector); insp.bank = bank; insp.extractor = ex; insp.threshold = 0.0
            for i in range(n_warm): insp.predict(imgs[i])
            rs = [insp.predict(im) for im in imgs]
            rows.append(dict(category=c, model="PatchCore", coreset_ratio=r,
                             lat_mean_ms=np.mean([x["ms_total"] for x in rs]), lat_median_ms=np.median([x["ms_total"] for x in rs]),
                             lat_std_ms=np.std([x["ms_total"] for x in rs]), lat_features_ms=np.mean([x["ms_features"] for x in rs]),
                             lat_search_ms=np.mean([x["ms_search"] for x in rs]), peak_rss_mb=_vmhwm_mb(), bank_mb=bank.nbytes / 2**20))
            print(c, r, round(rows[-1]["lat_mean_ms"], 1), "ms", flush=True)
        del ftr, flat
    pd.DataFrame(rows).to_csv(ROOT / "experiments/latency.csv", index=False)


def aggregate():
    rows = [json.loads(l) for l in RAW.read_text().splitlines() if l.strip()]
    df = pd.DataFrame([r for r in rows if "model" in r])
    df.to_csv(ROOT / "experiments/results.csv", index=False)
    print(df[["category","model","experiment","coreset_ratio","train_fraction","seed","image_auroc","pixel_auroc","aupro"]].round(4).to_string())

if __name__ == "__main__":
    {"eval-ae": eval_ae, "latency": latency, "aggregate": aggregate}[sys.argv[1]]()
