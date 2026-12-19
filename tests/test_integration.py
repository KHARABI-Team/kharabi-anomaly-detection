"""End-to-end checks with saved models and the dataset (skipped when they are not on this machine)."""
import numpy as np
import pytest

from src import registry

pytestmark = pytest.mark.skipif(not any(m.family == "PatchCore" and m.kind == "mvtec" for m in registry.list_models())
                                or not registry.data_root().exists(), reason="needs a saved model and MVTec data")


@pytest.fixture(scope="module")
def eng():
    from src.engine import Engine
    return Engine()


def _cat():
    return next(m.product for m in registry.list_models() if m.family == "PatchCore" and m.kind == "mvtec"
                and (registry.data_root() / m.product).exists())


def test_engine_normal_vs_defect_and_explanations(eng):
    from src.data import load_category
    c = _cat()
    d = load_category(registry.data_root(), c)
    mid = f"patchcore:{c}"
    good = d["test"][list(d["test_labels"]).index(0)]
    bad_i = int(np.argmax(d["test_labels"]))
    r_bad = eng.inspect(d["test"][bad_i], mid)
    r_good = eng.inspect(good, mid)
    assert r_bad.score > r_good.score
    if eng.model(mid).can_explain and r_bad.is_anomaly:
        e = r_bad.explanations[0]
        assert e.source and registry.resolve_source(e.source) is not None and e.ratio > 0
    if eng.model(mid).has_fast:
        f = eng.inspect(d["test"][bad_i], mid, fast=True)
        assert f.bank_rows < r_bad.bank_rows and f.mode == "fast"


def test_saved_threshold_reproduces(eng):
    """The stored image threshold must equal the 99th percentile of normal-validation scores recomputed now."""
    import torch
    from src.calibration import calibrate_bank
    from src.data import load_category
    from src.patchcore import embed_images
    c = _cat()
    m = eng.model(f"patchcore:{c}")
    d = load_category(registry.data_root(), c)
    full = calibrate_bank(m.base, embed_images(eng.extractor, d["val"]))
    assert abs(full["threshold"] - m.threshold) < 1e-3 * m.threshold
