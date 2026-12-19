"""Images for people: heat-map overlays on a fixed per-model colour scale, defect boxes, patch crops."""
from __future__ import annotations

import cv2
import numpy as np

BOX_RGB = (255, 255, 255)
STATUS_RGB = {"NORMAL": (17, 140, 80), "ANOMALY": (200, 40, 40)}


def heat_overlay(img: np.ndarray, amap: np.ndarray, lo: float | None = None, hi: float | None = None,
                 alpha: float = 0.45) -> np.ndarray:
    """JET overlay. With lo/hi from the model's pixel threshold the colours mean the same on every image
    (blue = far below the defect threshold, red = 1.5x it); without them the scale is per image."""
    lo = float(amap.min()) if lo is None else lo
    hi = float(amap.max()) if hi is None else hi
    disp = np.clip((amap - lo) / max(hi - lo, 1e-12) * 255, 0, 255).astype(np.uint8)
    if disp.shape != img.shape[:2]:
        disp = cv2.resize(disp, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
    hm = cv2.cvtColor(cv2.applyColorMap(disp, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(img, 1 - alpha, hm, alpha, 0)


def scale_for(pixel_threshold: float | None):
    return (0.5 * pixel_threshold, 1.5 * pixel_threshold) if pixel_threshold else (None, None)


def draw_regions(img: np.ndarray, regions, src_size: int = 256, labels: bool = True) -> np.ndarray:
    out = img.copy()
    s = out.shape[0] / src_size
    th = max(1, int(round(out.shape[0] / 256)))
    for i, r in enumerate(regions, 1):
        p0, p1 = (int(r.x0 * s), int(r.y0 * s)), (int(r.x1 * s) - 1, int(r.y1 * s) - 1)
        cv2.rectangle(out, p0, p1, (0, 0, 0), th + 2)
        cv2.rectangle(out, p0, p1, BOX_RGB, th, lineType=cv2.LINE_8 if not r.approximate else cv2.LINE_4)
        if labels:
            txt = f"#{i} {r.area_pct:.1f}%" + ("~" if r.approximate else "")
            fs = 0.4 * th
            (tw, tht), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
            y = p0[1] - 4 if p0[1] - tht - 6 > 0 else p1[1] + tht + 6
            cv2.rectangle(out, (p0[0], y - tht - 3), (p0[0] + tw + 4, y + 3), (0, 0, 0), -1)
            cv2.putText(out, txt, (p0[0] + 2, y), cv2.FONT_HERSHEY_SIMPLEX, fs, BOX_RGB, 1, cv2.LINE_AA)
    return out


def annotate(img: np.ndarray, res, size: int = 512, banner: bool = True) -> np.ndarray:
    """Overlay + boxes (+ a decision banner) for an InspectionResult."""
    base = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
    lo, hi = scale_for(res.pixel_threshold)
    out = heat_overlay(base, res.amap, lo, hi)
    out = draw_regions(out, res.regions, res.amap.shape[0])
    if banner:
        h = max(22, size // 14)
        col = STATUS_RGB["ANOMALY" if res.is_anomaly else "NORMAL"]
        cv2.rectangle(out, (0, 0), (size, h), col, -1)
        txt = f"{res.decision}  score {res.score:.2f} / thr {res.threshold:.2f}" + (
            f"  severity {res.severity}" if res.is_anomaly else "")
        cv2.putText(out, txt, (8, int(h * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, h / 38, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def crop(img: np.ndarray, cy: int, cx: int, half: int = 24, zoom: int = 4) -> np.ndarray:
    """Square crop centred on (cy, cx), clipped to the image, enlarged for display."""
    h, w = img.shape[:2]
    y0, x0 = int(np.clip(cy - half, 0, h - 2 * half)), int(np.clip(cx - half, 0, w - 2 * half))
    c = img[y0:y0 + 2 * half, x0:x0 + 2 * half]
    return cv2.resize(c, (2 * half * zoom, 2 * half * zoom), interpolation=cv2.INTER_NEAREST)
