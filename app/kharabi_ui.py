"""Shared state and widgets for the KHARABI Streamlit pages."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if sys.platform == "darwin":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src import history, registry
from src.data import preprocess_pil
from src.engine import Engine
from src.regions import SeverityRules
from src.render import annotate, crop
from src.style import (AXIS, BLUE, CRITICAL, DECISION_COLOR, GOOD, GRID, INK, INK2, MUTED, SERIOUS,
                       SEVERITY_COLOR, WARNING)

DISCLAIMER = ("Results are **candidate anomalies for human review**. Research prototype, not a certified "
              "inspection system; not for safety-critical or commercial decisions. Benchmark models are trained "
              "on MVTec AD (CC BY-NC-SA 4.0, non-commercial).")


@st.cache_resource(show_spinner="Loading the feature extractor (first run only)")
def engine() -> Engine:
    return Engine()


def ctx() -> dict:
    return st.session_state.get("ctx", {})


def current_model():
    return engine().model(ctx()["model_id"])


# ----------------------------------------------------------------------------------------- sidebar
def sidebar():
    with st.sidebar:
        prods = registry.products()
        if not prods:
            st.error("No saved models found in artifacts/models. Train them first (see README) or teach a product.")
            st.stop()
        if st.session_state.get("product") not in prods:
            st.session_state["product"] = next(iter(prods))
        product = st.selectbox("Product", list(prods), format_func=lambda k: prods[k], key="product")
        models = registry.models_for(product)
        fams = [m.family for m in models]
        if st.session_state.get("family") not in fams:
            st.session_state["family"] = fams[0]
        fam = st.radio("Model", fams, key="family", horizontal=True)
        info = next(m for m in models if m.family == fam)
        m = engine().model(info.model_id)
        if m.needs_upgrade:
            st.warning("This model has not been calibrated for defect boxes, fast mode and explanations.")
            if info.kind == "mvtec" and (registry.data_root() / info.product).exists():
                if st.button("Calibrate now (one-time, about a minute)", width="stretch"):
                    from src.calibration import upgrade_ae, upgrade_patchcore
                    with st.spinner("Calibrating on normal validation images"):
                        if info.family == "PatchCore":
                            upgrade_patchcore(info.path, engine().extractor, registry.data_root(), log=lambda x: None)
                        else:
                            upgrade_ae(info.path, registry.data_root(), log=lambda x: None)
                    engine().reload(info.model_id)
                    st.rerun()
            else:
                st.caption("Dataset not found, so run `python -m src.upgrade_models` where the data is.")
        fast = st.toggle("Fast mode (1 % memory bank)", key="fast", disabled=not m.has_fast,
                         help="Uses the first 10 % of the memory bank, which is exactly the 1 % coreset. "
                              "Experiment 2: image and pixel AUROC within 0.01 of the full bank, about 2x faster.")
        n_fb = m.feedback.count if m.feedback is not None else 0
        use_fb = st.toggle(f"Use operator feedback ({n_fb} item{'s' if n_fb != 1 else ''})", value=True,
                           key="use_fb", disabled=n_fb == 0)
        operator = st.text_input("Operator", key="operator", placeholder="name or ID (optional)")
        with st.expander("Severity rules"):
            r = SeverityRules()
            rules = SeverityRules(
                medium_margin=st.number_input("Medium if score/threshold >=", 1.0, 5.0, r.medium_margin, 0.05),
                high_margin=st.number_input("High if score/threshold >=", 1.0, 5.0, r.high_margin, 0.05),
                medium_area_pct=st.number_input("Medium if defect area % >=", 0.0, 100.0, r.medium_area_pct, 0.5),
                high_area_pct=st.number_input("High if defect area % >=", 0.0, 100.0, r.high_area_pct, 0.5))
            st.caption("A transparent operator aid, not a calibrated severity scale.")
        st.caption(DISCLAIMER)
    st.session_state["ctx"] = dict(model_id=info.model_id, info=info, product=product, family=fam,
                                   fast=bool(fast and m.has_fast), use_fb=bool(use_fb and n_fb > 0),
                                   operator=operator, rules=rules)


def inspect(img: np.ndarray, model_id: str | None = None, explain: bool = True):
    c = ctx()
    return engine().inspect(img, model_id or c["model_id"], fast=c["fast"], use_feedback=c["use_fb"],
                            explain=explain, rules=c["rules"])


def log(res, img, source, filename="", batch_id=None, ground_truth=None) -> int:
    thumb = annotate(img, res, size=256, banner=False) if res.is_anomaly else None
    return history.log(res, source, filename=filename, operator=ctx().get("operator", ""), batch_id=batch_id,
                       ground_truth=ground_truth, thumb_img=thumb)


def load_upload(f) -> np.ndarray:
    return preprocess_pil(Image.open(f))


# ----------------------------------------------------------------------------------------- results
def decision_badge(res, where=st):
    if res.is_anomaly:
        where.error(f"**ANOMALY** · severity **{res.severity}**", icon=":material/report:")
    else:
        where.success("**NORMAL** · no defect found", icon=":material/check_circle:")


def show_result(img: np.ndarray, res, key: str, explain: bool = True, demo_threshold: bool = False):
    a, b, c = st.columns([1, 1, 0.9])
    a.image(img, caption="Input (resized to 256 x 256)", width="stretch")
    b.image(annotate(img, res, size=512, banner=False), width="stretch",
            caption="Heat map on the model's fixed scale (blue = well below the defect threshold, red = 1.5x it); "
                    "white boxes = defect regions")
    with c:
        decision_badge(res)
        st.metric("Anomaly score", f"{res.score:.3f}", f"{res.margin:.2f}x threshold", delta_color="off")
        st.caption(f"Calibrated threshold {res.threshold:.3f} (99th percentile of normal validation scores"
                   f"{'; for taught products, a Gaussian 99 % bound on leave-one-out scores' if 'custom/' in res.model_id else ''}).")
        m1, m2 = st.columns(2)
        m1.metric("Regions", len(res.regions))
        m2.metric("Defect area", f"{res.area_pct:.1f} %")
        st.metric("Processing time", f"{res.ms['total']:.0f} ms",
                  f"features {res.ms['features']:.0f} · search {res.ms['search']:.0f} ms", delta_color="off")
        st.caption(f"{res.family} · {res.mode} memory bank" + (f" · {res.bank_rows:,} patches" if res.bank_rows else "")
                   + (f" · includes {res.feedback_items} feedback image(s)" if res.feedback_items else ""))
        if demo_threshold:
            dt = st.slider("Demo threshold (does not change the calibrated one)", float(res.threshold * 0.5),
                           float(max(res.score, res.threshold) * 1.5), float(res.threshold), key=f"{key}_demo",
                           format="%.3f")
            st.caption(f"Decision at demo threshold: **{'ANOMALY' if res.score > dt else 'NORMAL'}**")
    show_reasons(res)
    if res.regions:
        cause = {x.region: x.hint.split(":")[0] for x in res.reasons}
        rows = [dict(region=i, box=f"({r.x0},{r.y0})-({r.x1},{r.y1})", area_pct=round(r.area_pct, 2),
                     peak_vs_pixel_threshold=round(r.peak / res.pixel_threshold, 2) if res.pixel_threshold else None,
                     possible_cause=cause.get(i, ""), approximate=r.approximate) for i, r in enumerate(res.regions, 1)]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if explain and res.explanations:
        show_explanations(img, res)


def show_reasons(res):
    """'Why is it an anomaly?' in plain words: measured differences + a rule-based possible cause per region."""
    if not res.is_anomaly:
        st.caption(f":material/check_circle: **Why normal?** {res.reason_text}")
        return
    with st.container(border=True):
        st.markdown("**Why is it an anomaly?**")
        if not res.reasons:
            st.caption(res.reason_text + " Turn on explanations to see the reasons per region.")
            return
        for x in res.reasons[:4]:
            st.markdown(f"**Region {x.region}** · {x.location} · {x.size} · **{x.strength}** unlike normal "
                        f"({x.margin:.2f}x)  \n:material/lightbulb: Possible cause: **{x.hint}**")
            facts = [f"lightness {x.d_lightness:+.0f}", f"colour difference ΔE {x.d_colour:.0f}",
                     f"edges {x.d_edges_pct:+.0f} %", f"shape {x.elongation:.1f}:1"]
            st.caption(f"Measured against {x.reference}: " + " · ".join(facts))
        if len(res.reasons) > 4:
            st.caption(f"+{len(res.reasons) - 4} more region(s) in the table below.")
        st.caption("The cause is a rule-based hint from these measurements, not a diagnosis: the model only learned "
                   "what normal looks like and never saw labelled defect types.")


def show_explanations(img, res):
    with st.expander("Evidence: the closest normal patch behind each region", expanded=False):
        st.caption("PatchCore compares every 8 x 8-pixel cell with its memory of normal patches. For the most "
                   "anomalous cell of each region, the left crop is the inspected image and the right crop is the "
                   "nearest patch in normal memory, with how far apart they are.")
        for e in res.explanations[:3]:
            gy, gx = e.test_cell
            cols = st.columns([1, 1, 2])
            cols[0].image(crop(img, gy * 8 + 4, gx * 8 + 4), caption=f"Region {e.region}: inspected", width=160)
            p = registry.resolve_source(e.source) if e.source else None
            if p is not None:
                src = preprocess_pil(Image.open(p))
                sy, sx = e.source_cell
                cols[1].image(crop(src, sy * 8 + 4, sx * 8 + 4), caption="Closest normal patch", width=160)
            else:
                cols[1].info("Source image not on this machine")
            cols[2].markdown(
                f"**Distance {e.distance:.2f}**, which is **{e.ratio:.2f}x** the image threshold.  \n"
                f"Nearest normal patch: `{e.source}` at cell ({e.source_cell[0]}, {e.source_cell[1]})"
                + ("  \n_This normal patch was added by operator feedback._" if e.from_feedback else ""))


# ----------------------------------------------------------------------------------------- charts
def _theme(ch):
    return (ch.configure_view(stroke=None).configure_axis(labelColor=INK2, titleColor=INK2, gridColor=GRID,
                                                        domainColor=AXIS, tickColor=AXIS, labelFontSize=11)
            .configure_legend(labelColor=INK2, titleColor=INK2, orient="top").configure_title(color=INK, fontSize=14,
                                                                                            anchor="start"))


def cause_chart(df, title):
    """df: cause, images -> horizontal bars, one hue (identity is in the axis labels)."""
    bars = alt.Chart(df).mark_bar(color=BLUE, cornerRadiusEnd=4).encode(  # bar thickness follows the band: no overlap
        y=alt.Y("cause:N", sort="-x", title=None, scale=alt.Scale(paddingInner=0.35),
                axis=alt.Axis(labelOverlap=False, labelLimit=260)),
        x=alt.X("images:Q", title="flagged images", axis=alt.Axis(tickMinStep=1)), tooltip=["cause", "images"])
    txt = bars.mark_text(align="left", dx=4, color=INK2).encode(text="images:Q")
    return _theme((bars + txt).properties(height=max(140, 40 * len(df)), title=title))


def decision_scale():
    return alt.Scale(domain=["NORMAL", "ANOMALY"], range=[DECISION_COLOR["NORMAL"], DECISION_COLOR["ANOMALY"]])


def severity_scale():
    d = ["Low", "Medium", "High"]
    return alt.Scale(domain=d, range=[SEVERITY_COLOR[k] for k in d])


def margin_hist(df: pd.DataFrame, title="Score relative to the threshold"):
    base = alt.Chart(df).mark_bar(binSpacing=1, cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X("margin:Q", bin=alt.Bin(maxbins=40), title="score / threshold (1 = threshold)"),
        y=alt.Y("count():Q", title="images", stack=True),
        color=alt.Color("decision:N", scale=decision_scale(), title="Decision"),
        tooltip=[alt.Tooltip("decision:N"), alt.Tooltip("count():Q", title="images")])
    rule = alt.Chart(pd.DataFrame({"x": [1.0]})).mark_rule(color=INK, strokeDash=[4, 3]).encode(x="x:Q")
    return _theme((base + rule).properties(height=220, title=title))


def kpi_row(items):
    cols = st.columns(len(items))
    for c, (label, value, help_) in zip(cols, items):
        c.metric(label, value, help=help_)
