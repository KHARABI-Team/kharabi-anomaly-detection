from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import kharabi_ui as ui
from src import registry
from src.style import BLUE, INK
from src.teach import MIN_IMAGES, build_model, load_folder, save_product

st.title("Teach a new product")
st.caption("Photograph 10 to 30 good parts against the same background and lighting, upload them, and KHARABI "
           "builds a PatchCore model in seconds (about 4 s for 20 photos on 2 CPU cores): no defect images and no "
           "training loop.")

name = st.text_input("Product name", placeholder="e.g. Blue pen cap")
how = st.radio("Photos", ["Upload photos", "Folder on this computer"], horizontal=True, label_visibility="collapsed")
imgs = None
if how == "Upload photos":
    files = st.file_uploader("Photos of GOOD parts only", type=["png", "jpg", "jpeg", "bmp"], accept_multiple_files=True)
    if files:
        imgs = np.stack([ui.load_upload(f) for f in files])
else:
    folder = st.text_input("Folder of photos of GOOD parts")
    if folder and Path(folder).expanduser().is_dir():
        imgs, _ = load_folder(folder)
ratio = st.select_slider("Memory bank (coreset) size", options=[0.10, 0.25, 0.50], value=0.10,
                         format_func=lambda r: f"{r:.0%} of patches")
if imgs is not None:
    st.caption(f"{len(imgs)} photo(s)")
    st.image(list(imgs[:12]), width=96)
    if len(imgs) < MIN_IMAGES:
        st.error(f"At least {MIN_IMAGES} photos are needed (10 or more recommended).")
    elif len(imgs) < 10:
        st.warning("Fewer than 10 photos: the leave-one-out threshold will be noisy.")
    st.caption("Measured on held-out normal images: with 5-20 photos the threshold gives about 3 % false alarms "
               "on average (target 1 %). More photos, taken under the production lighting, lower it.")
    if name and len(imgs) >= MIN_IMAGES and st.button("Teach", type="primary", icon=":material/school:"):
        bar = st.progress(0.0)
        ck, rep = build_model(imgs, ui.engine().extractor, ratio, progress=lambda f, m: bar.progress(f, text=m))
        out = save_product(name, imgs, ck, rep)
        st.session_state["taught"] = dict(rep=rep, slug=out.name, name=name)
        ui.engine().reload()

t = st.session_state.get("taught")
if t:
    rep = t["rep"]
    st.success(f"**{t['name']}** learned from {rep['n_images']} photos in {rep['seconds_total']:.1f} s.")
    ui.kpi_row([("Photos", rep["n_images"], None), ("Memory bank", f"{rep['bank_rows']:,} patches", None),
                ("Threshold", f"{rep['threshold']:.3f}", "max(99th percentile, mean + 2.33 sd) of leave-one-out scores"),
                ("Time", f"{rep['seconds_total']:.1f} s", "features + coreset + calibration")])
    df = pd.DataFrame(dict(photo=np.arange(1, len(rep["loo_scores"]) + 1), score=rep["loo_scores"]))
    dots = alt.Chart(df).mark_circle(size=70, color=BLUE).encode(
        x=alt.X("photo:O", title="photo"), y=alt.Y("score:Q", title="leave-one-out score"), tooltip=["photo", "score"])
    rule = alt.Chart(pd.DataFrame({"y": [rep["threshold"]]})).mark_rule(color=INK, strokeDash=[4, 3]).encode(y="y:Q")
    st.altair_chart(ui._theme((dots + rule).properties(height=220, title="Each photo scored with itself left out "
                                                                        "(dashed = threshold)")), width="stretch")
    key = f"custom/{t['slug']}"
    if st.button("Use this product now", icon=":material/arrow_forward:"):
        st.session_state["product"] = key
        st.session_state["family"] = "PatchCore"
        st.rerun()
    st.markdown("#### Try it")
    f = st.file_uploader("A photo to check (good or defective)", type=["png", "jpg", "jpeg"], key="try")
    if f is not None:
        img = ui.load_upload(f)
        res = ui.engine().inspect(img, f"patchcore:{key}", rules=ui.ctx()["rules"])
        ui.show_result(img, res, key="try")
