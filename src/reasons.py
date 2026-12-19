"""Why is it an anomaly? Plain-language reasons for every flagged region (feature F9).

For each region the system measures, it does not guess:
  where      position on the part (top-left ... bottom-right) and size (% of the image)
  how far    score / threshold: slightly (< 1.2x), clearly (< 1.6x) or strongly unlike normal memory
  what       the region against a reference patch - the closest normal patch from training memory when
             PatchCore can point to it, otherwise the ring of pixels around the region in the same image:
             brightness (CIELAB L), colour (CIELAB Delta E), edges (mean Sobel gradient) and shape
             (elongation from second moments of the region).
From those numbers a fixed rule picks a *possible cause* (dark spot, line-like mark, colour change ...).
These are hypotheses for the operator, not a diagnosis: the models never saw a labelled defect type.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

from src import registry

HINTS = {
    "large": "large-area change: broken, missing or misplaced part",
    "line": "line-like mark: scratch, crack, cut or fold",
    "colour": "colour change: discolouration, stain or wrong colour",
    "dark": "dark spot: hole, contamination or burn mark",
    "bright": "bright spot: glare, residue or exposed material",
    "edges": "extra edges: scratch, crack or rough surface",
    "smooth": "missing texture: missing part or worn area",
    "shape": "shape change: bent, deformed or misaligned part",
}
_STRUCT = np.ones((3, 3), dtype=int)


@dataclass
class Reason:
    region: int
    text: str
    hint_key: str
    hint: str
    location: str
    size: str
    strength: str
    reference: str
    d_lightness: float
    d_colour: float
    d_edges_pct: float
    elongation: float
    core_pct: float = 0.0
    margin: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def _lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)  # L 0..100, a/b about -128..127


def _stats(rgb: np.ndarray, mask: np.ndarray | None = None):
    lab = _lab(rgb)
    L = lab[..., 0]
    g = np.hypot(cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3))
    sel = (slice(None), slice(None)) if mask is None else mask
    return lab[sel].reshape(-1, 3).mean(0), float(g[sel].mean())


@lru_cache(maxsize=256)
def _load_source(path: str) -> np.ndarray:
    """Training images referenced by explanations repeat a lot within a batch, so keep the resized copies."""
    return np.asarray(Image.open(path).convert("RGB").resize((256, 256), Image.BILINEAR))


def _crop(img, cy, cx, half=12):
    h, w = img.shape[:2]
    y0, x0 = int(np.clip(cy - half, 0, h - 2 * half)), int(np.clip(cx - half, 0, w - 2 * half))
    return img[y0:y0 + 2 * half, x0:x0 + 2 * half]


def _location(cx, cy, size=256) -> str:
    row = ("top", "middle", "bottom")[min(2, int(3 * cy / size))]
    col = ("left", "centre", "right")[min(2, int(3 * cx / size))]
    return "centre" if (row, col) == ("middle", "centre") else (f"{row} {col}" if row != "middle" else f"{col} side")


def _size(area_pct: float) -> str:
    return "tiny" if area_pct < 0.5 else "small" if area_pct < 2 else "medium" if area_pct < 10 else "large"


def _strength(margin: float) -> str:
    return "slightly" if margin < 1.2 else "clearly" if margin < 1.6 else "strongly"


def _component(amap, r, thr, core=True):
    """core=True: pixels at >= 75 % of the region's peak (and above the pixel threshold) connected to the peak.
    The smoothed map spreads every defect, so the core is closer to the defect's real size and shape.
    core=False: the whole connected region above the pixel threshold."""
    level = max(thr or 0.0, 0.75 * r.peak) if core else (thr if thr else 0.5 * r.peak)
    lab, _ = ndimage.label(amap >= level, structure=_STRUCT)
    k = lab[r.peak_y, r.peak_x]
    if k == 0:
        m = np.zeros_like(amap, dtype=bool)
        m[r.y0:r.y1, r.x0:r.x1] = True
        return m
    return lab == k


def _elongation(mask) -> float:
    ys, xs = np.nonzero(mask)
    if len(ys) < 5:
        return 1.0
    ev = np.sort(np.linalg.eigvalsh(np.cov(np.stack([xs, ys]).astype(np.float64))))
    return float(np.sqrt(max(ev[1], 1e-9) / max(ev[0], 1e-9)))


def choose_hint(core_pct, elong, dL, dE, d_edges) -> str:
    """Fixed, documented rule order (first match wins).
    core_pct = area of the region's core (>= 75 % of its peak) in % of the image; elong = long/short axis ratio;
    dL, dE = CIELAB lightness and colour difference to the reference; d_edges = edge-strength change in %."""
    if elong >= 3.0:                                   # clearly thin and long, whatever its colour
        return "line"
    if core_pct >= 12 and abs(dL) < 8 and dE < 10:     # big change without a single appearance cue
        return "large"
    if dE >= 10 and abs(dL) < 0.6 * dE:                # colour moved more than brightness
        return "colour"
    if dL <= -8:
        return "dark"
    if dL >= 8:
        return "bright"
    if elong >= 2.5:
        return "line"
    if d_edges >= 35:
        return "edges"
    if d_edges <= -35:
        return "smooth"
    return "shape"


def describe(img: np.ndarray, res, reference: str = "patch") -> list[Reason]:
    """Reasons for every region of a flagged InspectionResult (empty for a normal decision).
    reference: 'patch' = the closest normal patch (where it lies in its training image),
               'same_place' = the same position in the training image that the closest patch came from,
               'aligned' = the region's core pixels vs the same pixels of that training image,
               'ring' = the pixels just outside the region in the inspected image."""
    if not res.is_anomaly:
        return []
    expl = {e.region: e for e in (res.explanations or [])}
    peak1 = max(res.regions[0].peak, 1e-9) if res.regions else 1.0
    out = []
    for i, r in enumerate(res.regions, 1):
        mask = _component(res.amap, r, res.pixel_threshold)
        elong = _elongation(mask)
        core_pct = float(100 * mask.mean())
        cy, cx = (r.y0 + r.y1) / 2, (r.x0 + r.x1) / 2
        e = expl.get(i)
        ref_img, reference_txt = None, "the area around it"
        if e is not None and e.source and reference != "ring":
            p = registry.resolve_source(e.source)
            if p is not None:
                src = _load_source(str(p))
                gy, gx = e.test_cell
                if reference == "aligned":  # the region's core here vs the same pixels on the normal image
                    (lt, et), (lr, er) = _stats(img, mask), _stats(src, mask)
                else:
                    sy, sx = e.source_cell if reference == "patch" else e.test_cell
                    test_patch, ref_patch = _crop(img, gy * 8 + 4, gx * 8 + 4), _crop(src, sy * 8 + 4, sx * 8 + 4)
                    (lt, et), (lr, er) = _stats(test_patch), _stats(ref_patch)
                ref_img = True
                reference_txt = ("the closest normal patch" if reference == "patch"
                                 else "the same place on the closest normal image")
        if ref_img is None:  # ring just outside the whole flagged region, in the same image
            full = _component(res.amap, r, res.pixel_threshold, core=False)
            ring = ndimage.binary_dilation(full, iterations=12) & ~ndimage.binary_dilation(full, iterations=3)
            if ring.sum() < 20:
                ring = ~full if (~full).sum() >= 20 else np.ones_like(full)
            (lt, et), (lr, er) = _stats(img, mask), _stats(img, ring)
        dL = float(lt[0] - lr[0])
        dE = float(np.linalg.norm(lt - lr))
        d_edges = float(100 * (et - er) / max(er, 1e-6))
        key = choose_hint(core_pct, elong, dL, dE, d_edges)
        facts = []
        if dL <= -5:
            facts.append(f"lower lightness ({dL:+.0f})")
        elif dL >= 5:
            facts.append(f"higher lightness ({dL:+.0f})")
        if dE >= 10 and abs(dL) < 0.6 * dE:
            facts.append(f"a colour shift (Delta E {dE:.0f})")
        if d_edges >= 35:
            facts.append(f"more edges ({d_edges:+.0f} %)")
        elif d_edges <= -35:
            facts.append(f"fewer edges ({d_edges:+.0f} %)")
        if elong >= 2.5:
            facts.append(f"a line shape ({elong:.1f}:1)")
        what = ("shows " + (" and ".join(facts) if len(facts) < 3 else ", ".join(facts[:-1]) + " and " + facts[-1])
                if facts else "looks similar in brightness and colour but differs in local structure")
        # region 1 carries the image score; other regions are scaled by their peak relative to region 1
        margin = res.margin if i == 1 else res.margin * r.peak / peak1
        loc, size, strength = _location(cx, cy), _size(r.area_pct), _strength(margin)
        text = (f"Region {i} ({loc}, {size}, {r.area_pct:.1f} % of the image) is {strength} unlike normal memory "
                f"({margin:.2f}x the threshold). Compared with {reference_txt} it {what}. "
                f"Possible cause: {HINTS[key]}.")
        out.append(Reason(i, text, key, HINTS[key], loc, size, strength, reference_txt, round(dL, 2), round(dE, 2),
                          round(d_edges, 1), round(elong, 2), round(core_pct, 2), round(margin, 3)))
    return out


def summary(res, reasons) -> str:
    """One line for tables, PDFs and the history."""
    if not res.is_anomaly:
        return f"No region differs enough from normal memory (score {res.margin:.2f}x the threshold)."
    if not reasons:
        return f"Flagged at {res.margin:.2f}x the threshold."
    r = reasons[0]
    more = f" (+{len(reasons) - 1} more region{'s' if len(reasons) > 2 else ''})" if len(reasons) > 1 else ""
    return f"{r.strength.capitalize()} unlike normal at the {r.location}: {r.hint}{more}"
