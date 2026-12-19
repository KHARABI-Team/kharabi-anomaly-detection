"""Defect regions, boxes and severity from an anomaly map (feature F4).

A pixel belongs to a defect region when the anomaly map exceeds the model's *pixel threshold*: the 99th
percentile of the per-image map maximum over NORMAL validation images (or leave-one-out images for a
taught product). So about 1 % of normal images show any region at all - the same false-alarm target
as the image threshold. Regions are 8-connected components; a box is the component's bounding box.

Severity is a transparent, configurable rule on two measured quantities - how far the image score is
above its threshold (margin = score / threshold) and how much of the image the regions cover. It is an
operator aid, not a calibrated defect-severity scale (MVTec AD has no severity labels).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import ndimage

SEVERITY_LEVELS = ("None", "Low", "Medium", "High")
_STRUCT = np.ones((3, 3), dtype=int)


@dataclass
class Region:
    x0: int
    y0: int
    x1: int  # exclusive
    y1: int  # exclusive
    area_px: int
    area_pct: float
    peak: float
    peak_y: int
    peak_x: int
    mean: float
    approximate: bool = False  # True = image flagged but no pixel above the pixel threshold

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SeverityRules:
    medium_margin: float = 1.25
    high_margin: float = 1.60
    medium_area_pct: float = 5.0   # first defaults were 1 % / 5 %; raised after the first batch run showed
    high_area_pct: float = 15.0    # smoothed regions of large bottle breaks covering 7-48 % of the image


def _region(amap: np.ndarray, comp: np.ndarray, approximate=False) -> Region:
    ys, xs = np.nonzero(comp)
    vals = amap[ys, xs]
    k = int(vals.argmax())
    h, w = amap.shape
    return Region(x0=int(xs.min()), y0=int(ys.min()), x1=int(xs.max()) + 1, y1=int(ys.max()) + 1,
                  area_px=int(len(ys)), area_pct=float(100.0 * len(ys) / (h * w)), peak=float(vals[k]),
                  peak_y=int(ys[k]), peak_x=int(xs[k]), mean=float(vals.mean()), approximate=approximate)


def extract_regions(amap: np.ndarray, pixel_threshold: float, min_area_px: int = 16,
                    max_regions: int = 5) -> list[Region]:
    """Connected components of amap > pixel_threshold, largest peak first."""
    lab, n = ndimage.label(amap > pixel_threshold, structure=_STRUCT)
    regions = [_region(amap, lab == i) for i in range(1, n + 1)]
    regions = [r for r in regions if r.area_px >= min_area_px]
    return sorted(regions, key=lambda r: r.peak, reverse=True)[:max_regions]


def fallback_region(amap: np.ndarray, frac: float = 0.8) -> Region:
    """For an image flagged by its score whose map never crosses the pixel threshold: the component
    around the map maximum at `frac` of the peak, marked approximate."""
    lab, _ = ndimage.label(amap >= frac * float(amap.max()), structure=_STRUCT)
    py, px = np.unravel_index(int(amap.argmax()), amap.shape)
    return _region(amap, lab == lab[py, px], approximate=True)


def severity(is_anomaly: bool, margin: float, area_pct: float, rules: SeverityRules = SeverityRules()) -> str:
    if not is_anomaly:
        return "None"
    if margin >= rules.high_margin or area_pct >= rules.high_area_pct:
        return "High"
    if margin >= rules.medium_margin or area_pct >= rules.medium_area_pct:
        return "Medium"
    return "Low"


def box_hits(regions: list[Region], gt_mask: np.ndarray, cover: float = 0.5):
    """Region-level localisation check used in the feature evaluation.

    Returns (found, n_gt, true_boxes, n_boxes): a ground-truth component is *found* when the union of
    predicted boxes covers >= `cover` of its pixels; a predicted box is *true* when it contains at least
    one ground-truth pixel."""
    boxes = np.zeros_like(gt_mask, dtype=bool)
    true_boxes = 0
    for r in regions:
        boxes[r.y0:r.y1, r.x0:r.x1] = True
        true_boxes += int(gt_mask[r.y0:r.y1, r.x0:r.x1].any())
    lab, n = ndimage.label(gt_mask > 0, structure=_STRUCT)
    found = sum(int(boxes[lab == i].mean() >= cover) for i in range(1, n + 1))
    return found, n, true_boxes, len(regions)
