import tempfile
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

import kharabi_ui as ui
from src import history, registry
from src.batch import read_folder, read_zip, run_batch
from src.report_pdf import build_batch_report

c = ui.ctx()
st.title("Batch inspection")
st.caption("Inspect many images at once, then download a CSV and a PDF inspection report (feature F5).")

how = st.radio("Input", ["Upload images", "Upload a .zip", "Folder on this computer"], horizontal=True,
               label_visibility="collapsed")
items = []
if how == "Upload images":
    files = st.file_uploader("Images", type=["png", "jpg", "jpeg", "bmp"], accept_multiple_files=True)
    items = [(f.name, ui.load_upload(f)) for f in files or []]
elif how == "Upload a .zip":
    z = st.file_uploader("Zip of images (folders allowed)", type=["zip"])
    if z is not None:
        items = read_zip(z.getvalue())
else:
    default = str(registry.data_root() / c["product"] / "test") if c["info"].kind == "mvtec" else ""
    folder = st.text_input("Folder path (searched recursively)", value=default)
    if folder and Path(folder).expanduser().is_dir():
        items = read_folder(folder)
st.caption(f"{len(items)} image(s) ready" if items else "No images yet.")

if items and st.button(f"Inspect {len(items)} image(s)", type="primary", icon=":material/play_arrow:"):
    bar = st.progress(0.0, text="Inspecting")
    rows, flagged, results = run_batch(ui.engine(), items, c["model_id"], fast=c["fast"], use_feedback=c["use_fb"],
                                       rules=c["rules"], progress=lambda i, n: bar.progress(i / n, text=f"{i}/{n}"))
    bid = history.new_batch_id()
    for (name, img), r in zip(items, results):
        ui.log(r, img, "batch", filename=name, batch_id=bid)
    bar.empty()
    st.session_state["batch"] = dict(rows=rows, flagged=flagged, bid=bid, model=c["model_id"])

b = st.session_state.get("batch")
if b:
    df = pd.DataFrame(b["rows"])
    n, bad = len(df), int((df.decision == "ANOMALY").sum())
    ui.kpi_row([("Inspected", f"{n}", None), ("Flagged", f"{bad} ({100 * bad / n:.1f} %)", None),
                ("Passed", f"{n - bad}", None), ("Mean latency", f"{df.latency_ms.mean():.0f} ms", "per image, CPU")])
    st.altair_chart(ui.margin_hist(df), width="stretch")
    df["cause"] = df["possible_cause"].fillna("").str.split(":").str[0]
    st.dataframe(df[["filename", "score", "margin", "decision", "severity", "n_regions", "area_pct", "cause", "reason",
                     "latency_ms"]],
                 hide_index=True, width="stretch",
                 column_config={"margin": st.column_config.NumberColumn("score / threshold", format="%.2f"),
                                "area_pct": st.column_config.NumberColumn("defect area %", format="%.2f"),
                                "cause": st.column_config.TextColumn("possible cause"),
                                "reason": st.column_config.TextColumn("why", width="large")})
    causes = df.loc[df.decision == "ANOMALY", "cause"].replace("", pd.NA).dropna()
    if len(causes):
        st.altair_chart(ui.cause_chart(causes.value_counts().rename_axis("cause").reset_index(name="images"),
                                       "Possible causes in this batch"), width="stretch")
    d1, d2 = st.columns(2)
    d1.download_button("Download CSV", df.to_csv(index=False), f"kharabi_{b['bid']}.csv", "text/csv",
                       icon=":material/download:", width="stretch")
    if "pdf" not in b:
        m = ui.engine().model(b["model"])
        with st.spinner("Building the PDF report"), tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            build_batch_report(tmp.name, b["rows"], b["flagged"],
                               dict(batch_id=b["bid"], product=m.info.display_name, model=b["model"],
                                    mode=b["rows"][0]["mode"], operator=c.get("operator", "")))
            b["pdf"] = Path(tmp.name).read_bytes()
    d2.download_button("Download PDF report", b["pdf"], f"kharabi_{b['bid']}.pdf", "application/pdf",
                       icon=":material/picture_as_pdf:", width="stretch", type="primary")
    if b["flagged"]:
        st.markdown(f"#### Flagged images ({len(b['flagged'])})")
        names = list(b["flagged"])
        for i in range(0, min(len(names), 24), 4):
            cols = st.columns(4)
            for col, nm in zip(cols, names[i:i + 4]):
                r = df[df.filename == nm].iloc[0]
                col.image(b["flagged"][nm], caption=f"{nm} · x{r.margin:.2f} · {r.severity} · {r.cause}", width="stretch")
        if len(names) > 24:
            st.caption(f"Showing 24 of {len(names)}; the PDF report contains all of them.")
