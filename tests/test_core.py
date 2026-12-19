"""Unit tests for the inspection-system modules (no dataset needed)."""
import numpy as np
import pytest
import torch

from src.patchcore import MemoryBank


def test_torch_search_matches_faiss():
    faiss = pytest.importorskip("faiss")  # noqa: F841
    g = torch.Generator().manual_seed(0)
    bank, q = torch.randn(3000, 64, generator=g), torch.randn(500, 64, generator=g)
    dt, it = MemoryBank(bank, "torch").search(q)
    df, if_ = MemoryBank(bank, "faiss").search(q)
    assert torch.equal(it, if_)
    assert torch.allclose(dt.float(), df.float(), atol=1e-3)


def test_memory_bank_add_keeps_exact_search():
    bank = MemoryBank(torch.eye(4))
    bank.add(torch.tensor([[0.0, 0.0, 0.0, 5.0]]))
    d, i = bank.search(torch.tensor([[0.0, 0.0, 0.0, 4.9]]))
    assert int(i[0]) == 4 and abs(float(d[0]) - 0.1) < 1e-4


def test_regions_boxes_and_severity():
    from src.regions import SeverityRules, box_hits, extract_regions, fallback_region, severity
    yy, xx = np.mgrid[0:256, 0:256]
    amap = 10 * np.exp(-((yy - 60) ** 2 + (xx - 60) ** 2) / 200) + 6 * np.exp(-((yy - 180) ** 2 + (xx - 200) ** 2) / 100)
    regs = extract_regions(amap.astype(np.float32), pixel_threshold=3.0)
    assert len(regs) == 2 and regs[0].peak > regs[1].peak
    assert regs[0].x0 < 60 < regs[0].x1 and regs[0].y0 < 60 < regs[0].y1
    assert fallback_region(amap).approximate
    r = SeverityRules()
    assert severity(False, 3.0, 50, r) == "None"
    assert severity(True, 1.1, 0.5, r) == "Low"
    assert severity(True, 1.3, 0.5, r) == "Medium"
    assert severity(True, 1.1, 20.0, r) == "High"
    gt = np.zeros((256, 256), np.uint8)
    gt[55:66, 55:66] = 1
    found, n_gt, true_boxes, n_boxes = box_hits(regs, gt)
    assert (found, n_gt, true_boxes, n_boxes) == (1, 1, 1, 2)


def test_feedback_select_add_undo(tmp_path, monkeypatch):
    import src.feedback as fb
    monkeypatch.setattr(fb, "FEEDBACK_DIR", tmp_path)
    store = fb.FeedbackStore("patchcore:unit", coreset_ratio=0.10)
    store.path, store.img_dir = tmp_path / "unit.pt", tmp_path / "unit"
    g = torch.Generator().manual_seed(1)
    base = MemoryBank(torch.randn(200, 16, generator=g))
    feats = torch.randn(32, 32, 16, generator=g) * 3
    picks = fb.FeedbackStore.select(feats.reshape(-1, 16), base, 103)
    d0, _ = base.search(feats.reshape(-1, 16))
    assert int(picks[0]) == int(d0.argmax())  # farthest patch first
    e = store.add(feats, np.zeros((256, 256, 3), np.uint8), base, operator="t", score_before=1.0)
    assert e["rows_added"] == 103 and store.count == 1 and store.rows.shape == (103, 16)
    again = fb.FeedbackStore("patchcore:unit")
    again.path = store.path
    assert store.undo_last()["rows_added"] == 103 and store.count == 0 and store.rows.shape[0] == 0


def test_leave_one_out_excludes_own_patches():
    from src.teach import loo_scores
    g = torch.Generator().manual_seed(2)
    a = torch.randn(1, 32, 32, 8, generator=g)
    feats = torch.cat([a, a, torch.randn(1, 32, 32, 8, generator=g) * 4])  # images 0 and 1 identical
    bank = feats.reshape(-1, 8)
    owner = torch.arange(bank.shape[0]) // 1024
    s, m = loo_scores(feats, bank, owner)
    assert s[0] < 0.01 and s[1] < 0.01 and s[2] > 1.0  # a duplicate covers its twin (float32 noise only)


def test_history_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("KHARABI_DB", str(tmp_path / "h.db"))
    from src import history
    from src.engine import InspectionResult
    r = InspectionResult("patchcore:x", "PatchCore", "x", 2.0, 1.0, 0.9, "ANOMALY", 2.0, "High", [],
                         np.zeros((256, 256), np.float32), dict(total=10.0))
    rid = history.log(r, "unit", filename="a.png", thumb_img=np.zeros((64, 64, 3), np.uint8))
    history.set_feedback(rid, "false_alarm")
    df = history.load()
    assert len(df) == 1 and df.feedback.iloc[0] == "false_alarm" and df.decision.iloc[0] == "ANOMALY"


def test_pdf_report_builds(tmp_path):
    from src.report_pdf import build_batch_report
    rows = [dict(filename=f"f{i}.png", score=float(i), threshold=5.0, margin=i / 5, decision="ANOMALY" if i > 5 else
                 "NORMAL", severity="High" if i > 8 else ("Low" if i > 5 else "None"), n_regions=int(i > 5),
                 area_pct=1.0 * (i > 5), latency_ms=100.0, mode="full") for i in range(12)]
    flagged = {r["filename"]: np.full((256, 256, 3), 120, np.uint8) for r in rows if r["decision"] == "ANOMALY"}
    out = build_batch_report(tmp_path / "r.pdf", rows, flagged, dict(batch_id="T1", product="p", model="m", mode="full"))
    data = open(out, "rb").read()
    assert data[:4] == b"%PDF" and len(data) > 5000


def test_reason_rules_and_text():
    from src.reasons import choose_hint, describe
    from src.engine import InspectionResult
    from src.regions import extract_regions
    assert choose_hint(1.0, 4.0, -20, 21, 80) == "line"          # thin and long wins over darkness
    assert choose_hint(12.0, 1.5, 2, 3, 10) == "large"           # big change without an appearance cue
    assert choose_hint(12.0, 1.5, 15, 16, 10) == "bright"        # big but clearly brighter
    assert choose_hint(1.0, 1.2, 1, 20, 0) == "colour"
    assert choose_hint(1.0, 1.2, -12, 13, 0) == "dark"
    assert choose_hint(1.0, 1.2, 0, 2, 60) == "edges"
    assert choose_hint(1.0, 1.2, 0, 2, -60) == "smooth"
    assert choose_hint(1.0, 1.2, 0, 2, 0) == "shape"
    img = np.full((256, 256, 3), 180, np.uint8)
    img[100:140, 60:200] = 40                                    # a dark bar on the right half... a long dark mark
    yy, xx = np.mgrid[0:256, 0:256]
    amap = (3 * np.exp(-((yy - 120) ** 2) / 300 - ((xx - 130) ** 2) / 3000)).astype(np.float32)
    regs = extract_regions(amap, pixel_threshold=1.0)
    res = InspectionResult("patchcore:x", "PatchCore", "x", 1.5, 1.0, 1.0, "ANOMALY", 1.5, "Medium", regs, amap,
                           dict(total=1.0))
    rs = describe(img, res)
    assert len(rs) == len(regs) >= 1
    r = rs[0]
    assert r.d_lightness < -8 and r.hint_key in ("dark", "line") and r.reference == "the area around it"
    assert "Possible cause" in r.text and r.strength == "clearly" and r.location == "centre"
    res.reasons = rs
    assert res.summary()["possible_cause"] == r.hint and res.reason_text.startswith("Clearly unlike normal")
    normal = InspectionResult("patchcore:x", "PatchCore", "x", 0.5, 1.0, 1.0, "NORMAL", 0.5, "None", [], amap,
                              dict(total=1.0))
    assert describe(img, normal) == [] and normal.reason_text.startswith("No region differs")


def test_history_migrates_old_database(tmp_path, monkeypatch):
    import sqlite3
    db = tmp_path / "old.db"
    with sqlite3.connect(db) as c:  # the v1 schema, before possible_cause/reason existed
        c.execute("CREATE TABLE inspections (id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, source TEXT, batch_id TEXT, "
                  "product TEXT, model_id TEXT, family TEXT, mode TEXT, model_version TEXT, filename TEXT, score REAL, "
                  "threshold REAL, margin REAL, decision TEXT, severity TEXT, n_regions INTEGER, area_pct REAL, "
                  "latency_ms REAL, operator TEXT, ground_truth TEXT, feedback TEXT, thumb TEXT)")
        c.execute("INSERT INTO inspections (ts, decision) VALUES ('2026-01-01T00:00:00+00:00', 'NORMAL')")
    monkeypatch.setenv("KHARABI_DB", str(db))
    from src import history
    from src.engine import InspectionResult
    r = InspectionResult("patchcore:x", "PatchCore", "x", 2.0, 1.0, 0.9, "ANOMALY", 2.0, "High", [],
                         np.zeros((256, 256), np.float32), dict(total=10.0))
    history.log(r, "unit", filename="b.png")
    df = history.load()
    assert len(df) == 2 and {"possible_cause", "reason"} <= set(df.columns)
    assert df.iloc[1]["reason"].startswith("Flagged at 2.00x")
