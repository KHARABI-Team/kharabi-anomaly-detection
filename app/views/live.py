import random
import tempfile
import time
from pathlib import Path

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

import kharabi_ui as ui
from src import history, registry
from src.batch import read_zip
from src.data import IMG_EXT, preprocess_pil
from src.render import annotate
from src.style import DECISION_COLOR, INK

c = ui.ctx()
st.title("Live inspection")
mode = st.radio("Source", ["Production-line simulator", "Webcam stream", "Video file", "Browser snapshot"],
                horizontal=True, label_visibility="collapsed")


def square(frame_rgb, zoom=1.0):
    h, w = frame_rgb.shape[:2]
    s = int(min(h, w) / max(zoom, 1.0))
    y0, x0 = (h - s) // 2, (w - s) // 2
    return cv2.resize(frame_rgb[y0:y0 + s, x0:x0 + s], (256, 256), interpolation=cv2.INTER_AREA)


def strip(thumbs):
    if not thumbs:
        return None
    tiles = []
    for t, dec in thumbs[-8:]:
        tile = cv2.resize(t, (96, 96))
        col = (17, 140, 80) if dec == "NORMAL" else (200, 40, 40)
        tiles.append(cv2.copyMakeBorder(tile, 5, 5, 5, 5, cv2.BORDER_CONSTANT, value=col))
    return np.concatenate(tiles, axis=1)


if mode == "Production-line simulator":
    st.caption("Streams images past the inspection station one by one, like parts on a conveyor, and logs every "
               "decision to the dashboard. With dataset test images the true label is known, so live accuracy is "
               "shown too.")
    test_dir = registry.data_root() / c["product"] / "test"
    src = st.radio("Parts", ["Dataset test images", "Upload a .zip"], horizontal=True,
                   disabled=not test_dir.exists())
    items = []
    if src == "Dataset test images" and test_dir.exists():
        for p in sorted(test_dir.rglob("*")):
            if p.suffix.lower() in IMG_EXT:
                items.append((f"{p.parent.name}/{p.name}", p, p.parent.name))
    else:
        z = st.file_uploader("Zip of part images", type=["zip"])
        if z is not None:
            items = [(n, im, None) for n, im in read_zip(z.getvalue())]
    a, b, d = st.columns(3)
    n_items = a.number_input("Parts to run", 1, max(1, len(items)), min(40, max(1, len(items))))
    delay = b.slider("Seconds between parts", 0.0, 3.0, 0.3, 0.1)
    shuffle = d.checkbox("Shuffle order", True)
    run = st.toggle("Start the line", disabled=not items)
    frame, side = st.columns([1.3, 1])
    view, info = frame.empty(), side.empty()
    belt = st.empty()
    if run and items:
        seq = list(items)
        if shuffle:
            random.Random(int(time.time())).shuffle(seq)
        seq = seq[: int(n_items)]
        bid = history.new_batch_id("L")
        stats = dict(n=0, bad=0, tp=0, fp=0, fn=0, tn=0, ms=[])
        thumbs, t_start = [], time.perf_counter()
        for name, obj, gt in seq:
            img = preprocess_pil(Image.open(obj)) if isinstance(obj, Path) else obj
            res = ui.inspect(img, explain=False)
            truth = None if gt is None else ("good" if gt == "good" else "defect")
            ui.log(res, img, "simulator", filename=name, batch_id=bid, ground_truth=gt)
            stats["n"] += 1
            stats["bad"] += res.is_anomaly
            stats["ms"].append(res.ms["total"])
            if truth:
                k = ("tp" if res.is_anomaly else "fn") if truth == "defect" else ("fp" if res.is_anomaly else "tn")
                stats[k] += 1
            view.image(annotate(img, res, size=512), caption=name + (f" · truth: {gt}" if gt else ""),
                       width="stretch")
            fps = stats["n"] / (time.perf_counter() - t_start)
            txt = (f"### {'ANOMALY' if res.is_anomaly else 'NORMAL'}\n"
                   f"**Parts inspected:** {stats['n']}  \n**Flagged:** {stats['bad']} "
                   f"({100 * stats['bad'] / stats['n']:.0f} %)  \n**First-pass yield:** "
                   f"{100 * (1 - stats['bad'] / stats['n']):.0f} %  \n**Latency:** {np.mean(stats['ms']):.0f} ms/part · "
                   f"{fps:.2f} parts/s")
            if gt is not None:
                tp, fp, fn, tn = stats["tp"], stats["fp"], stats["fn"], stats["tn"]
                txt += (f"\n\n**Against ground truth**  \ncaught defects {tp}/{tp + fn} · escapes {fn} · "
                        f"false alarms {fp}/{fp + tn}")
            info.markdown(txt)
            thumbs.append((img, res.decision))
            belt.image(strip(thumbs), caption="Last 8 parts (green = pass, red = flagged)")
            time.sleep(delay)
        st.success(f"Line stopped after {stats['n']} parts · batch {bid} is on the Dashboard.")

elif mode == "Webcam stream":
    st.caption("Reads frames from a camera attached to the computer running this app (OpenCV). Centre the part "
               "in the square. On macOS, allow camera access for your terminal or VS Code the first time.")
    a, b, d = st.columns(3)
    cam = a.number_input("Camera index", 0, 9, 0)
    zoom = b.slider("Zoom (centre crop)", 1.0, 3.0, 1.0, 0.1)
    log_every = d.slider("Log one frame every (s)", 0.5, 10.0, 2.0, 0.5)
    run = st.toggle("Start camera")
    view, info = st.columns([1.3, 1])
    vslot, islot = view.empty(), info.empty()
    if run:
        cap = cv2.VideoCapture(int(cam))
        try:
            if not cap.isOpened():
                st.error("Could not open the camera. Check the index and camera permissions.")
            else:
                n, t0, last_log = 0, time.perf_counter(), 0.0
                while True:
                    ok, fr = cap.read()
                    if not ok:
                        st.warning("Camera stopped sending frames.")
                        break
                    img = square(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), zoom)
                    res = ui.inspect(img, explain=False)
                    n += 1
                    vslot.image(annotate(img, res, size=512), width="stretch")
                    islot.markdown(f"### {res.decision}\nscore {res.score:.2f} / {res.threshold:.2f} · severity "
                                   f"{res.severity}  \n{n / (time.perf_counter() - t0):.1f} frames/s · "
                                   f"{res.ms['total']:.0f} ms/frame"
                                   + (f"  \n**Why:** {res.reason_text}" if res.is_anomaly else ""))
                    if time.perf_counter() - last_log >= log_every:
                        ui.log(res, img, "webcam", filename=f"frame_{n:06d}")
                        last_log = time.perf_counter()
        finally:
            cap.release()

elif mode == "Video file":
    f = st.file_uploader("Video (mp4, mov, avi)", type=["mp4", "mov", "avi", "m4v"])
    a, b = st.columns(2)
    stride = a.slider("Inspect every n-th frame", 1, 30, 5)
    zoom = b.slider("Zoom (centre crop)", 1.0, 3.0, 1.0, 0.1)
    if f is not None and st.button("Analyse video", type="primary"):
        with tempfile.NamedTemporaryFile(suffix=Path(f.name).suffix, delete=False) as tmp:
            tmp.write(f.getvalue())
        cap = cv2.VideoCapture(tmp.name)
        fps_v = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        rows, worst, i = [], None, 0
        bar, slot = st.progress(0.0), st.empty()
        bid = history.new_batch_id("V")
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if i % stride == 0:
                img = square(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), zoom)
                res = ui.inspect(img, explain=False)
                rows.append(dict(t=i / fps_v, score=res.score, threshold=res.threshold, decision=res.decision))
                if worst is None or res.score > worst[1].score:
                    worst = (img, res)
                if res.is_anomaly:
                    ui.log(res, img, "video", filename=f"{f.name}@{i / fps_v:.2f}s", batch_id=bid)
                slot.image(annotate(img, res, size=384), caption=f"t = {i / fps_v:.1f} s")
            i += 1
            if total:
                bar.progress(min(1.0, i / total))
        cap.release()
        bar.empty()
        if rows:
            df = pd.DataFrame(rows)
            line = alt.Chart(df).mark_line(strokeWidth=2, color="#2a78d6").encode(
                x=alt.X("t:Q", title="time (s)"), y=alt.Y("score:Q", title="anomaly score"),
                tooltip=["t", "score", "decision"])
            pts = alt.Chart(df[df.decision == "ANOMALY"]).mark_circle(size=60, color=DECISION_COLOR["ANOMALY"]).encode(
                x="t:Q", y="score:Q", tooltip=["t", "score"])
            thr = alt.Chart(pd.DataFrame({"y": [df.threshold.iloc[0]]})).mark_rule(color=INK, strokeDash=[4, 3]).encode(
                y="y:Q")
            st.altair_chart(ui._theme((line + pts + thr).properties(height=240, title="Score over the video "
                                                                                      "(dashed = threshold)")),
                            width="stretch")
            n_bad = int((df.decision == "ANOMALY").sum())
            st.markdown(f"**{len(df)}** frames inspected · **{n_bad}** flagged ({100 * n_bad / len(df):.0f} %)")
            st.image(annotate(worst[0], worst[1], size=512), caption="Highest-scoring frame", width=420)

else:
    f = st.camera_input("Take a photo")
    if f is not None:
        img = ui.load_upload(f)
        res = ui.inspect(img)
        ui.log(res, img, "snapshot", filename="snapshot.jpg")
        ui.show_result(img, res, key="snap")
