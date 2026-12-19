"""Batch inspection report as PDF (feature F5): summary, score distribution, every result, flagged images."""
from __future__ import annotations

import io
from collections import Counter
from datetime import datetime
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image as RLImage, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

from src.style import AXIS, BLUE, CRITICAL, GOOD, GRID, INK, INK2, MUTED, SEVERITY_COLOR, SURFACE

DISCLAIMER = ("Candidate anomalies for human review. Research prototype, not a certified inspection system. "
              "Benchmark models trained on MVTec AD (CC BY-NC-SA 4.0).")


def short_cause(hint: str) -> str:
    """'line-like mark: scratch, crack, cut or fold' -> 'line-like mark'."""
    return (hint or "").split(":")[0].strip()


def _png(fig) -> io.BytesIO:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    buf.seek(0)
    return buf


def margin_chart(margins: np.ndarray, decisions: list[str]) -> io.BytesIO:
    """Histogram of score / threshold; the threshold sits at 1.0 for every model."""
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    m = np.asarray(margins, float)
    hi = max(2.0, float(np.nanmax(m)) * 1.05) if len(m) else 2.0
    bins = np.linspace(0, hi, 41)
    ok = np.array([d == "NORMAL" for d in decisions])
    ax.hist(m[ok], bins=bins, color=GOOD, alpha=0.85, label=f"NORMAL ({ok.sum()})", edgecolor=SURFACE, lw=0.6)
    ax.hist(m[~ok], bins=bins, color=CRITICAL, alpha=0.85, label=f"ANOMALY ({(~ok).sum()})", edgecolor=SURFACE, lw=0.6)
    ax.axvline(1.0, color=INK, lw=1.2, ls="--")
    ax.text(1.0, ax.get_ylim()[1] * 0.95, " threshold", color=INK, fontsize=8, va="top")
    ax.set_xlabel("score / threshold", color=INK2, fontsize=8)
    ax.set_ylabel("images", color=INK2, fontsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=7.5)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.set_facecolor(SURFACE)
    return _png(fig)


def _img(arr: np.ndarray, w_cm: float) -> RLImage:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=88)
    buf.seek(0)
    return RLImage(buf, width=w_cm * cm, height=w_cm * cm * arr.shape[0] / arr.shape[1])


def build_batch_report(path, rows: list[dict], flagged: dict, meta: dict) -> str:
    """rows: one dict per image (filename, score, threshold, margin, decision, severity, n_regions, area_pct,
    latency_ms); flagged: filename -> annotated uint8 image; meta: product, model, mode, operator, batch_id."""
    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Title"], fontSize=18, textColor=colors.HexColor(INK), spaceAfter=4)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=12, textColor=colors.HexColor(INK), spaceBefore=10)
    body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9, leading=12, textColor=colors.HexColor(INK2))
    small = ParagraphStyle("s", parent=body, fontSize=7.5, leading=9)
    n = len(rows)
    n_bad = sum(r["decision"] == "ANOMALY" for r in rows)
    lat = [r["latency_ms"] for r in rows if r.get("latency_ms") == r.get("latency_ms")]
    sev = {k: sum(r["severity"] == k for r in rows) for k in ("Low", "Medium", "High")}

    def on_page(c, doc):
        c.saveState()
        c.setFont("Helvetica", 7)
        c.setFillColor(colors.HexColor(MUTED))
        c.drawString(1.6 * cm, 1.15 * cm, DISCLAIMER)
        c.drawRightString(A4[0] - 1.6 * cm, 0.7 * cm, f"page {doc.page}")
        c.restoreState()

    story = [Paragraph("KHARABI inspection report", h1),
             Paragraph(f"Batch <b>{meta.get('batch_id', '-')}</b> &middot; generated "
                       f"{datetime.now().strftime('%Y-%m-%d %H:%M')}", body), Spacer(1, 8)]
    info = [["Product", meta.get("product", "-"), "Images inspected", f"{n}"],
            ["Model", meta.get("model", "-"), "Flagged as anomaly", f"{n_bad} ({100 * n_bad / max(n, 1):.1f} %)"],
            ["Memory bank", meta.get("mode", "-"), "Passed", f"{n - n_bad}"],
            ["Threshold", f"{rows[0]['threshold']:.4g}" if rows else "-", "Mean latency",
             f"{np.mean(lat):.0f} ms" if lat else "-"],
            ["Operator", meta.get("operator") or "-", "Severity Low / Med / High",
             f"{sev['Low']} / {sev['Medium']} / {sev['High']}"]]
    t = Table(info, colWidths=[3 * cm, 5.6 * cm, 4.2 * cm, 4.4 * cm])
    t.setStyle(TableStyle([("FONT", (0, 0), (-1, -1), "Helvetica", 9),
                           ("FONT", (0, 0), (0, -1), "Helvetica-Bold", 9), ("FONT", (2, 0), (2, -1), "Helvetica-Bold", 9),
                           ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor(INK)),
                           ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor(GRID)),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    story += [t, Paragraph("Score distribution", h2),
              Paragraph("Each image's score divided by the model's calibrated threshold; right of the dashed line = "
                        "flagged. The threshold is the 99th percentile of normal validation scores.", body),
              RLImage(margin_chart([r["margin"] for r in rows], [r["decision"] for r in rows]), width=17 * cm,
                      height=6.1 * cm)]
    story += [Paragraph("All results", h2)]
    hdr = ["#", "File", "Score", "Score/thr", "Decision", "Severity", "Regions", "Area %", "ms", "Possible cause"]
    data = [hdr] + [[str(i + 1), Paragraph(str(r["filename"])[:60], small), f"{r['score']:.3f}", f"{r['margin']:.2f}",
                     r["decision"], r["severity"], str(r["n_regions"]), f"{r['area_pct']:.2f}",
                     f"{r['latency_ms']:.0f}", Paragraph(short_cause(r.get("possible_cause", "")), small)]
                    for i, r in enumerate(rows)]
    tt = Table(data, colWidths=[0.7 * cm, 3.7 * cm, 1.3 * cm, 1.5 * cm, 1.7 * cm, 1.5 * cm, 1.3 * cm, 1.3 * cm, 1.0 * cm,
                                3.6 * cm], repeatRows=1)
    style = [("FONT", (0, 0), (-1, -1), "Helvetica", 7.5), ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 7.5),
             ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor(INK)), ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor(AXIS)),
             ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor(GRID)), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]
    for i, r in enumerate(rows, 1):
        if r["decision"] == "ANOMALY":
            style.append(("TEXTCOLOR", (4, i), (5, i), colors.HexColor(CRITICAL)))
            style.append(("FONT", (4, i), (5, i), "Helvetica-Bold", 7.5))
    tt.setStyle(TableStyle(style))
    story.append(tt)
    causes = Counter(short_cause(r.get("possible_cause", "")) for r in rows if r["decision"] == "ANOMALY")
    causes.pop("", None)
    if causes:
        story += [Paragraph("Possible causes of the flagged images", h2),
                  Paragraph("For every flagged region the system compares brightness, colour, edges and shape with the "
                            "closest normal patch in memory and names a likely cause with a fixed rule. These are hints "
                            "for the operator, not a diagnosis: the model never saw labelled defect types.", body)]
        ct = Table([["Possible cause", "Images"]] + [[k, str(v)] for k, v in causes.most_common()],
                   colWidths=[8 * cm, 2 * cm])
        ct.setStyle(TableStyle([("FONT", (0, 0), (-1, -1), "Helvetica", 8.5), ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8.5),
                                ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor(INK)),
                                ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor(AXIS)),
                                ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor(GRID)), ("ALIGN", (1, 0), (1, -1), "RIGHT")]))
        story.append(ct)
    if flagged:
        story += [PageBreak(), Paragraph(f"Flagged images ({len(flagged)})", h2),
                  Paragraph("Heat-map colours use the model's fixed scale (blue = well below the defect threshold, "
                            "red = 1.5x it). White boxes = regions above the pixel threshold; ~ = approximate.", body),
                  Spacer(1, 6)]
        by_name = {r["filename"]: r for r in rows}
        cells = []
        for name, arr in flagged.items():
            r = by_name.get(name, {})
            cap = Paragraph(f"<b>{name}</b><br/>score {r.get('score', float('nan')):.3f} "
                            f"(x{r.get('margin', float('nan')):.2f}) &middot; severity {r.get('severity', '-')} "
                            f"&middot; {r.get('n_regions', 0)} region(s)"
                            + (f"<br/><i>Why:</i> {escape(r['reason'])}" if r.get("reason") else ""), small)
            cells.append([_img(arr, 5.4), cap])
        grid = [[cells[i + j] if i + j < len(cells) else "" for j in range(3)] for i in range(0, len(cells), 3)]
        gt = Table(grid, colWidths=[5.8 * cm] * 3)
        gt.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("BOTTOMPADDING", (0, 0), (-1, -1), 10)]))
        story.append(gt)
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm, topMargin=1.5 * cm,
                            bottomMargin=1.8 * cm, title=f"KHARABI inspection report {meta.get('batch_id', '')}",
                            author="KHARABI")
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    return str(path)
