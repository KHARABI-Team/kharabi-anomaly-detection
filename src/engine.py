"""Inference engine shared by the app, the batch CLI and the feature experiments.

  engine = Engine()
  res = engine.inspect(img_uint8_256x256x3, "patchcore:bottle", fast=False, use_feedback=True)
  res.decision, res.score, res.regions, res.severity, res.explanations, res.ms
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from src.feedback import PATCHES, FeedbackStore
from src.patchcore import FeatureExtractor, MemoryBank, blur_maps, patch_scores_to_maps
from src.reasons import describe, summary as reason_summary
from src.regions import SeverityRules, extract_regions, fallback_region, severity
from src import registry

GRID, CELL = 32, 8  # 32 x 32 feature grid on a 256 x 256 image -> one cell = 8 x 8 pixels


@dataclass
class Explanation:
    region: int
    test_cell: tuple
    distance: float
    ratio: float
    source: str | None
    source_cell: tuple | None
    from_feedback: bool


@dataclass
class InspectionResult:
    model_id: str
    family: str
    product: str
    score: float
    threshold: float
    pixel_threshold: float | None
    decision: str
    margin: float
    severity: str
    regions: list
    amap: np.ndarray
    ms: dict
    mode: str = "full"
    feedback_items: int = 0
    bank_rows: int = 0
    explanations: list = field(default_factory=list)
    reasons: list = field(default_factory=list)
    feats: torch.Tensor | None = None

    @property
    def reason_text(self) -> str:
        return reason_summary(self, self.reasons)

    @property
    def is_anomaly(self) -> bool:
        return self.decision == "ANOMALY"

    @property
    def area_pct(self) -> float:
        return float(sum(r.area_pct for r in self.regions))

    @property
    def model_version(self) -> str:
        return f"{self.model_id}|{self.mode}|fb{self.feedback_items}"

    def summary(self) -> dict:
        return dict(model_id=self.model_id, family=self.family, product=self.product, mode=self.mode,
                    model_version=self.model_version, score=round(self.score, 5), threshold=round(self.threshold, 5),
                    margin=round(self.margin, 4), decision=self.decision, severity=self.severity,
                    n_regions=len(self.regions), area_pct=round(self.area_pct, 3),
                    latency_ms=round(self.ms.get("total", float("nan")), 1),
                    possible_cause=self.reasons[0].hint if self.reasons else "", reason=self.reason_text)


def _finish(model, amap, score, thr, pthr, rules, ms, mode, fb, rows) -> InspectionResult:
    anom = score > thr
    regions = []
    if anom:
        regions = extract_regions(amap, pthr) if pthr else []
        regions = regions or [fallback_region(amap)]
    area = float(sum(r.area_pct for r in regions))
    margin = score / thr if thr else float("nan")
    return InspectionResult(model.info.model_id, model.family, model.info.product, float(score), float(thr),
                            None if pthr is None else float(pthr), "ANOMALY" if anom else "NORMAL", float(margin),
                            severity(anom, margin, area, rules), regions, amap, ms, mode, fb, rows)


class PatchCoreModel:
    family = "PatchCore"

    def __init__(self, info: registry.ModelInfo, extractor: FeatureExtractor):
        self.info, self.extractor = info, extractor
        ck = torch.load(info.path, map_location="cpu", weights_only=True)
        self.base = ck["bank"].float().contiguous()
        self.base_src = ck.get("bank_src")
        self.base_sources = list(ck.get("sources") or [])
        self.threshold = float(ck["threshold"])
        self.pixel_threshold = ck.get("pixel_threshold")
        self.fast = ck.get("fast")
        self.ratio = float(ck.get("coreset_ratio", 0.10))
        self.meta = {k: v for k, v in ck.items() if k not in ("bank", "bank_src", "sources", "val_scores")}
        self.feedback = FeedbackStore(info.model_id, self.ratio)
        self._cache: dict = {}
        self.lock = threading.Lock()

    @property
    def has_fast(self) -> bool:
        return self.fast is not None

    @property
    def can_explain(self) -> bool:
        return self.base_src is not None and bool(self.base_sources)

    @property
    def needs_upgrade(self) -> bool:
        return self.pixel_threshold is None or not self.has_fast or not self.can_explain

    def thresholds(self, fast: bool):
        if fast and self.has_fast:
            return float(self.fast["threshold"]), float(self.fast["pixel_threshold"])
        return self.threshold, self.pixel_threshold

    def bank(self, fast=False, use_feedback=True):
        fast = fast and self.has_fast
        key = (fast, use_feedback, self.feedback.version)
        if key not in self._cache:
            n = int(self.fast["rows"]) if fast else self.base.shape[0]
            rows, src, sources = self.base[:n], None, list(self.base_sources)
            if self.base_src is not None:
                src = self.base_src[:n]
            if use_feedback and self.feedback.count:
                rows = torch.cat([rows, self.feedback.rows])
                if src is not None:
                    src = torch.cat([src, self.feedback.src + len(sources) * PATCHES])
                sources = sources + self.feedback.sources
            self._cache = {key: (MemoryBank(rows), src, sources, len(self.base_sources))}
        return self._cache[key]

    @torch.inference_mode()
    def features(self, img: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(np.ascontiguousarray(img).copy()).permute(2, 0, 1).float().div_(255.0).unsqueeze(0)
        return self.extractor(x)[0]

    def predict(self, img, fast=False, use_feedback=True, explain=True, rules=SeverityRules()) -> InspectionResult:
        with self.lock:
            t0 = time.perf_counter()
            f = self.features(img)
            t1 = time.perf_counter()
            bank, src, sources, n_base = self.bank(fast, use_feedback)
            d, ix = bank.search(f)
            t2 = time.perf_counter()
            amap = patch_scores_to_maps(d.unsqueeze(0))[0]
            thr, pthr = self.thresholds(fast)
            mode = "fast" if (fast and self.has_fast) else "full"
            fb = self.feedback.count if use_feedback else 0
            res = _finish(self, amap, float(d.max()), thr, pthr, rules, {}, mode, fb, bank.size)
            if explain and src is not None:
                res.explanations = self._explain(res, d, ix, src, sources, n_base, thr)
            res.reasons = describe(img, res)  # a few ms; without explanations the reference is the ring around the region
            res.feats = f
            t3 = time.perf_counter()
            res.ms = dict(total=(t3 - t0) * 1e3, features=(t1 - t0) * 1e3, search=(t2 - t1) * 1e3,
                          post=(t3 - t2) * 1e3)
            return res

    @staticmethod
    def _explain(res, d, ix, src, sources, n_base, thr) -> list:
        out = []
        for i, r in enumerate(res.regions, 1):
            gy0, gy1 = r.y0 // CELL, (r.y1 - 1) // CELL + 1
            gx0, gx1 = r.x0 // CELL, (r.x1 - 1) // CELL + 1
            sub = d[gy0:gy1, gx0:gx1]
            k = int(sub.argmax())
            gy, gx = gy0 + k // sub.shape[1], gx0 + k % sub.shape[1]
            s = int(src[int(ix[gy, gx])])
            img_i, pos = divmod(s, PATCHES)
            ref = sources[img_i] if img_i < len(sources) else None
            dist = float(d[gy, gx])
            out.append(Explanation(i, (int(gy), int(gx)), dist, dist / thr, ref, divmod(pos, GRID), img_i >= n_base))
        return out

    def add_feedback(self, res: InspectionResult, img: np.ndarray, operator="", fast=False):
        with self.lock:
            bank, *_ = self.bank(fast, True)
            entry = self.feedback.add(res.feats, img, bank, operator=operator, score_before=res.score)
            self._cache.clear()
        after = self.predict(img, fast=fast, use_feedback=True, explain=False)
        self.feedback.set_score_after(after.score)
        entry["score_after"] = after.score
        return entry, after

    def undo_feedback(self):
        with self.lock:
            e = self.feedback.undo_last()
            self._cache.clear()
            return e


class AEModel:
    family = "Autoencoder"
    has_fast = False
    can_explain = False
    feedback = None

    def __init__(self, info: registry.ModelInfo):
        from src.autoencoder import load_ae
        self.info = info
        self.model, ck = load_ae(info.path)
        self.threshold = float(ck["threshold"])
        self.pixel_threshold = ck.get("pixel_threshold")
        self.meta = {k: v for k, v in ck.items() if k not in ("state_dict", "val_scores")}
        self.lock = threading.Lock()

    @property
    def needs_upgrade(self) -> bool:
        return self.pixel_threshold is None

    def thresholds(self, fast=False):
        return self.threshold, self.pixel_threshold

    @torch.no_grad()
    def predict(self, img, fast=False, use_feedback=False, explain=True, rules=SeverityRules()) -> InspectionResult:
        from src.autoencoder import error_map, image_score_from_map
        with self.lock:
            t0 = time.perf_counter()
            x = torch.from_numpy(np.ascontiguousarray(img).copy()).permute(2, 0, 1).float().div(255.0).unsqueeze(0)
            e = error_map(x, self.model(x))
            score = float(image_score_from_map(e)[0])  # raw map, exactly as in the benchmark
            t1 = time.perf_counter()
            amap = blur_maps(e.numpy())[0]  # smoothed for display and regions
            res = _finish(self, amap, score, self.threshold, self.pixel_threshold, rules, {}, "full", 0, 0)
            res.reasons = describe(img, res)
            t2 = time.perf_counter()
            res.ms = dict(total=(t2 - t0) * 1e3, features=(t1 - t0) * 1e3, search=0.0, post=(t2 - t1) * 1e3)
            return res


class Engine:
    """Lazy, thread-safe cache of models sharing one frozen feature extractor."""

    def __init__(self):
        self._ex = None
        self._models: dict = {}
        self._lock = threading.Lock()

    @property
    def extractor(self) -> FeatureExtractor:
        with self._lock:
            if self._ex is None:
                self._ex = FeatureExtractor()
            return self._ex

    def model(self, model_id: str):
        if model_id not in self._models:
            info = registry.get(model_id)
            self._models[model_id] = (PatchCoreModel(info, self.extractor) if info.family == "PatchCore"
                                      else AEModel(info))
        return self._models[model_id]

    def reload(self, model_id: str | None = None):
        if model_id is None:
            self._models.clear()
        else:
            self._models.pop(model_id, None)

    def inspect(self, img: np.ndarray, model_id: str, **kw) -> InspectionResult:
        return self.model(model_id).predict(img, **kw)
