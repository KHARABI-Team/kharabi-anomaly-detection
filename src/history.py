"""Inspection history in SQLite (feeds the dashboard, feature F6). One row per inspected image."""
from __future__ import annotations

import os
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from PIL import Image

from src.data import ROOT

COLUMNS = ["id", "ts", "source", "batch_id", "product", "model_id", "family", "mode", "model_version", "filename",
           "score", "threshold", "margin", "decision", "severity", "n_regions", "area_pct", "latency_ms",
           "operator", "ground_truth", "feedback", "thumb", "possible_cause", "reason"]
_ADDED = {"possible_cause": "TEXT", "reason": "TEXT"}  # columns added after v1; old databases are migrated in place
_lock = threading.Lock()


def db_path() -> Path:
    return Path(os.environ.get("KHARABI_DB", ROOT / "artifacts" / "kharabi.db"))


def thumbs_dir() -> Path:
    return db_path().parent / "history"


def _conn():
    db_path().parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(db_path(), timeout=10, check_same_thread=False)
    c.execute("""CREATE TABLE IF NOT EXISTS inspections (
        id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, source TEXT, batch_id TEXT, product TEXT, model_id TEXT,
        family TEXT, mode TEXT, model_version TEXT, filename TEXT, score REAL, threshold REAL, margin REAL,
        decision TEXT, severity TEXT, n_regions INTEGER, area_pct REAL, latency_ms REAL, operator TEXT,
        ground_truth TEXT, feedback TEXT, thumb TEXT, possible_cause TEXT, reason TEXT)""")
    have = {r[1] for r in c.execute("PRAGMA table_info(inspections)")}
    for col, typ in _ADDED.items():
        if col not in have:
            c.execute(f"ALTER TABLE inspections ADD COLUMN {col} {typ}")
    return c


def new_batch_id(prefix="B") -> str:
    return f"{prefix}{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"


def log(res, source: str, filename: str = "", operator: str = "", batch_id: str | None = None,
        ground_truth: str | None = None, thumb_img=None, ts: str | None = None) -> int:
    s = res.summary()
    row = dict(ts=ts or datetime.now(timezone.utc).isoformat(timespec="milliseconds"), source=source,
               batch_id=batch_id, product=s["product"], model_id=s["model_id"], family=s["family"], mode=s["mode"],
               model_version=s["model_version"], filename=filename, score=s["score"], threshold=s["threshold"],
               margin=s["margin"], decision=s["decision"], severity=s["severity"], n_regions=s["n_regions"],
               area_pct=s["area_pct"], latency_ms=s["latency_ms"], operator=operator, ground_truth=ground_truth,
               feedback=None, thumb=None, possible_cause=s.get("possible_cause", ""), reason=s.get("reason", ""))
    with _lock, _conn() as c:
        cur = c.execute(f"INSERT INTO inspections ({','.join(row)}) VALUES ({','.join('?' * len(row))})",
                        list(row.values()))
        rid = int(cur.lastrowid)
        if thumb_img is not None:
            thumbs_dir().mkdir(parents=True, exist_ok=True)
            p = thumbs_dir() / f"{rid}.jpg"
            Image.fromarray(thumb_img).save(p, quality=85)
            c.execute("UPDATE inspections SET thumb=? WHERE id=?", (str(p.relative_to(ROOT)) if p.is_relative_to(ROOT)
                                                                     else str(p), rid))
    return rid


def set_feedback(rid: int, value: str):
    with _lock, _conn() as c:
        c.execute("UPDATE inspections SET feedback=? WHERE id=?", (value, int(rid)))


def load(since: str | None = None, until: str | None = None) -> pd.DataFrame:
    q, args = "SELECT * FROM inspections", []
    if since or until:
        q += " WHERE 1=1" + (" AND ts >= ?" if since else "") + (" AND ts < ?" if until else "")
        args = [a for a in (since, until) if a]
    with _lock, _conn() as c:
        df = pd.read_sql_query(q + " ORDER BY id", c, params=args)
    if not df.empty:
        df["ts"] = pd.to_datetime(df["ts"], utc=True, format="ISO8601")
    return df


def clear():
    with _lock, _conn() as c:
        c.execute("DELETE FROM inspections")
    if thumbs_dir().exists():
        for p in thumbs_dir().glob("*.jpg"):
            p.unlink()
