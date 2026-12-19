from datetime import timedelta

import altair as alt
import pandas as pd
import streamlit as st

import kharabi_ui as ui
from src import history, registry
from src.data import ROOT
from src.style import BLUE, INK2, MUTED

st.title("Dashboard")
df = history.load()
if df.empty:
    st.info("No inspections yet. Run the production-line simulator on the Live page, a batch, or single "
            "inspections; every decision is logged here.")
    st.stop()

names = registry.products()
f1, f2, f3, f4 = st.columns([1.4, 1.2, 1.2, 1])
lo, hi = df.ts.min().date(), df.ts.max().date()
rng = f1.date_input("Dates", (lo, hi), min_value=lo, max_value=hi)
prods = f2.multiselect("Product", sorted(df["product"].unique()), format_func=lambda k: names.get(k, k))
srcs = f3.multiselect("Source", sorted(df.source.unique()))
fams = f4.multiselect("Model", sorted(df.family.unique()))
v = df.copy()
if isinstance(rng, tuple) and len(rng) == 2:
    v = v[(v.ts.dt.date >= rng[0]) & (v.ts.dt.date <= rng[1])]
for col, sel in (("product", prods), ("source", srcs), ("family", fams)):
    if sel:
        v = v[v[col].isin(sel)]
if v.empty:
    st.warning("No inspections match the filters.")
    st.stop()

n, bad = len(v), int((v.decision == "ANOMALY").sum())
fb = v.feedback.fillna("")
k = st.columns(5)
k[0].metric("Inspected", f"{n:,}", border=True)
k[1].metric("Flag rate", f"{100 * bad / n:.1f} %", f"{bad:,} flagged", delta_color="off", border=True)
k[2].metric("Median latency", f"{v.latency_ms.median():.0f} ms", border=True)
k[3].metric("Operator reviews", f"{int((fb != '').sum()):,}",
            f"{int((fb == 'false_alarm').sum())} false alarms", delta_color="off", border=True)
k[4].metric("Review queue", f"{int((fb == 'missed_defect').sum())}", "missed defects", delta_color="off", border=True)

span = v.ts.max() - v.ts.min()
unit, label = (("yearmonthdatehoursminutes", "minute") if span < timedelta(hours=3) else
               ("yearmonthdatehours", "hour") if span < timedelta(days=4) else ("yearmonthdate", "day"))
v["product_name"] = v["product"].map(lambda p: names.get(p, p))
left, right = st.columns([1.6, 1])
with left:
    ch = alt.Chart(v).mark_bar(stroke="#fcfcfb", strokeWidth=1).encode(
        x=alt.X(f"{unit}(ts):T", title=label),
        y=alt.Y("count():Q", title="inspections", stack=True),
        color=alt.Color("decision:N", scale=ui.decision_scale(), title="Decision"),
        order=alt.Order("decision:N", sort="descending"),
        tooltip=[alt.Tooltip(f"{unit}(ts):T", title=label), "decision:N", alt.Tooltip("count():Q", title="images")])
    st.altair_chart(ui._theme(ch.properties(height=260, title="Inspections over time")), width="stretch")
with right:
    by = v.groupby("product_name").agg(n=("id", "size"), flagged=("decision", lambda s: (s == "ANOMALY").sum()))
    by["flag_rate"] = by.flagged / by.n
    by = by.reset_index()
    bars = alt.Chart(by).mark_bar(color=BLUE, cornerRadiusEnd=4, height=18).encode(
        y=alt.Y("product_name:N", title=None, sort="-x"), x=alt.X("flag_rate:Q", title="flag rate", axis=alt.Axis(format="%")),
        tooltip=["product_name", "n", "flagged", alt.Tooltip("flag_rate:Q", format=".1%")])
    txt = bars.mark_text(align="left", dx=4, color=INK2).encode(text=alt.Text("flag_rate:Q", format=".0%"))
    st.altair_chart(ui._theme((bars + txt).properties(height=260, title="Flag rate by product")), width="stretch")

left, right = st.columns([1.6, 1])
with left:
    st.altair_chart(ui.margin_hist(v), width="stretch")
with right:
    s = v[v.decision == "ANOMALY"]
    if len(s):
        sev = alt.Chart(s).mark_bar(cornerRadiusEnd=4, height=22).encode(
            y=alt.Y("severity:N", sort=["Low", "Medium", "High"], title=None), x=alt.X("count():Q", title="flagged images"),
            color=alt.Color("severity:N", scale=ui.severity_scale(), legend=None),
            tooltip=["severity", alt.Tooltip("count():Q", title="images")])
        st.altair_chart(ui._theme(sev.properties(height=220, title="Severity of flagged images")), width="stretch")

if "possible_cause" in v and (v.decision == "ANOMALY").any():
    cz = v.loc[v.decision == "ANOMALY", "possible_cause"].fillna("").str.split(":").str[0].replace("", pd.NA).dropna()
    if len(cz):
        st.altair_chart(ui.cause_chart(cz.value_counts().rename_axis("cause").reset_index(name="images"),
                                       "Most common possible causes (why images were flagged)"), width="stretch")
        st.caption("Rule-based hints from brightness, colour, edge and shape differences against normal memory; "
                   "older records logged before this feature have no cause.")

gt = v[v.ground_truth.notna()]
if len(gt):
    st.markdown("#### Accuracy against known labels (simulator runs on dataset test images)")
    truth = gt.ground_truth != "good"
    pred = gt.decision == "ANOMALY"
    tp, fn, fp, tn = int((truth & pred).sum()), int((truth & ~pred).sum()), int((~truth & pred).sum()), int((~truth & ~pred).sum())
    a = st.columns(4)
    a[0].metric("Defects caught", f"{tp}/{tp + fn}", f"recall {tp / max(tp + fn, 1):.1%}", delta_color="off", border=True)
    a[1].metric("Escapes", f"{fn}", "defects passed as normal", delta_color="off", border=True)
    a[2].metric("False alarms", f"{fp}/{fp + tn}", f"FPR {fp / max(fp + tn, 1):.1%}", delta_color="off", border=True)
    a[3].metric("Precision", f"{tp / max(tp + fp, 1):.1%}", border=True)

st.markdown("#### Recent flagged images")
fl = v[(v.decision == "ANOMALY") & v.thumb.notna()].sort_values("id", ascending=False).head(12)
if len(fl):
    cols = st.columns(6)
    for i, (_, r) in enumerate(fl.iterrows()):
        p = ROOT / r.thumb
        if p.exists():
            fb_txt = f" · {r.feedback.replace('_', ' ')}" if isinstance(r.feedback, str) and r.feedback else ""
            cols[i % 6].image(str(p), caption=f"{r.filename} · {r.severity}{fb_txt}", width="stretch")
q = v[fb == "missed_defect"]
if len(q):
    st.markdown("#### Review queue (reported missed defects)")
    st.dataframe(q[["ts", "product_name", "filename", "score", "threshold", "operator"]], hide_index=True, width="stretch")

with st.expander("All records"):
    st.dataframe(v.drop(columns=["thumb"]), hide_index=True, width="stretch")
    st.download_button("Download CSV", v.drop(columns=["thumb"]).to_csv(index=False), "kharabi_history.csv",
                       "text/csv", icon=":material/download:")
    if st.checkbox("I want to delete the whole history") and st.button("Clear history", type="primary"):
        history.clear()
        st.rerun()
