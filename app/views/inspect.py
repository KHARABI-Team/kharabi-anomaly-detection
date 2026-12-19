import numpy as np
import pandas as pd
import streamlit as st

import kharabi_ui as ui
from src import history, registry
from src.data import get_image_paths, preprocess_pil
from PIL import Image

c = ui.ctx()
st.title("Inspect an image")
st.caption(f"Product **{registry.products()[c['product']]}** · model **{c['family']}** · "
           f"{'fast (1 %)' if c['fast'] else 'full'} memory bank. Change these in the sidebar.")

src_tab = st.radio("Image source", ["Upload", "Camera snapshot", "Dataset sample"], horizontal=True,
                   label_visibility="collapsed")
img, name = None, None
if src_tab == "Upload":
    f = st.file_uploader("Product image", type=["png", "jpg", "jpeg", "bmp"])
    if f is not None:
        img, name = ui.load_upload(f), f.name
elif src_tab == "Camera snapshot":
    f = st.camera_input("Take a photo of the product (centre it and fill the frame)")
    if f is not None:
        img, name = ui.load_upload(f), "camera.jpg"
else:
    test_dir = registry.data_root() / c["product"] / "test"
    if c["info"].kind != "mvtec" or not test_dir.exists():
        st.info("Dataset samples exist only for MVTec categories whose data is on this machine.")
    else:
        types = sorted(p.name for p in test_dir.iterdir() if p.is_dir())
        a, b = st.columns([1, 2])
        t = a.selectbox("Test folder", types, index=types.index("good") if "good" in types else 0)
        paths = get_image_paths(test_dir / t)
        i = b.slider("Image", 0, len(paths) - 1, 0)
        img, name = preprocess_pil(Image.open(paths[i])), f"{t}/{paths[i].name}"
        st.caption("Test images are for demonstration; they were never used for training or thresholds.")

others = [m for m in registry.models_for(c["product"]) if m.model_id != c["model_id"]]
compare = st.toggle("Compare with the other model", disabled=not others,
                    help="Runs both models on the same image (feature F8).")

if img is not None and st.button("Inspect", type="primary", icon=":material/search:"):
    res = ui.inspect(img)
    rid = ui.log(res, img, "inspect", filename=name)
    st.session_state["last"] = dict(img=img, res=res, name=name, rid=rid,
                                    other=ui.inspect(img, others[0].model_id) if compare and others else None)
    st.session_state.setdefault("session_rows", []).append(dict(file=name, **res.summary()))

last = st.session_state.get("last")
if last and last["res"].model_id in (c["model_id"], getattr(last.get("other"), "model_id", None)):
    res, img = last["res"], last["img"]
    st.subheader(last["name"])
    if last["other"] is None:
        ui.show_result(img, res, key="main", demo_threshold=True)
    else:
        left, right = st.columns(2)
        for col, r in ((left, res), (right, last["other"])):
            with col:
                st.markdown(f"#### {r.family}")
                ui.decision_badge(r)
                st.image(ui.annotate(img, r, size=512, banner=False), width="stretch")
                st.caption(f"score {r.score:.3f} · threshold {r.threshold:.3f} · {r.margin:.2f}x · "
                           f"{len(r.regions)} region(s) · {r.ms['total']:.0f} ms")
    # ---- operator feedback (F3)
    st.divider()
    st.markdown("#### Operator review")
    m = ui.current_model()
    fb_ok = res.family == "PatchCore" and m.feedback is not None
    b1, b2, b3 = st.columns(3)
    if res.is_anomaly:
        if b1.button("Confirm defect", icon=":material/check:", width="stretch"):
            history.set_feedback(last["rid"], "confirmed_defect")
            st.toast("Logged as a confirmed defect")
        if b2.button("False alarm: this part is normal", icon=":material/undo:", width="stretch", disabled=not fb_ok,
                     help="Adds this image's most novel patches to the normal memory (no retraining). Undo it on "
                          "the Models page."):
            entry, after = m.add_feedback(res, img, operator=c.get("operator", ""), fast=c["fast"])
            history.set_feedback(last["rid"], "false_alarm")
            st.session_state["last"]["res"] = after
            st.success(f"Added {entry['rows_added']} patches to normal memory. Score {entry['score_before']:.3f} -> "
                       f"{entry['score_after']:.3f} (threshold {after.threshold:.3f}): now **{after.decision}**.")
    else:
        if b1.button("Agree: normal", icon=":material/check:", width="stretch"):
            history.set_feedback(last["rid"], "confirmed_normal")
            st.toast("Logged")
        if b2.button("Missed defect", icon=":material/flag:", width="stretch",
                     help="Sends the image to the review queue; a normal-only model cannot learn defects."):
            history.set_feedback(last["rid"], "missed_defect")
            st.toast("Added to the review queue on the Dashboard")
    b3.caption("Every decision is logged with the operator name; feedback changes are reversible.")

rows = st.session_state.get("session_rows")
if rows:
    st.divider()
    st.markdown("#### This session")
    df = pd.DataFrame(rows)
    st.dataframe(df, hide_index=True, width="stretch")
    st.download_button("Download CSV", df.to_csv(index=False), "kharabi_session.csv", "text/csv",
                       icon=":material/download:")
