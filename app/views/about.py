from pathlib import Path

import pandas as pd
import streamlit as st

import kharabi_ui as ui
from src.data import ROOT

st.title("Method and limits")
st.markdown("""
**How it decides.** Each image is resized to 256 x 256. PatchCore describes every 8 x 8-pixel cell with frozen
ImageNet WideResNet-50-2 features (layer2 + layer3) and measures the distance to the closest *normal* patch in its
memory bank. The image score is the largest distance; the image is flagged when the score exceeds the threshold, the
99th percentile of scores on normal validation images (about 1 % false alarms on normal parts). The autoencoder
baseline instead scores the reconstruction error.

**What the system adds.** Teach a new product from a few photos (leave-one-out threshold), live and simulated
production-line inspection, defect boxes with a transparent severity rule, operator feedback that extends the normal
memory without retraining (reversible, logged), batch PDF reports, a dashboard, an explanation that shows the
nearest normal patch behind every flagged region, and a plain-language answer to **"why is it an anomaly?"**: for each
region the system measures lightness, colour (CIELAB ΔE), edge strength and shape against that normal patch and names a
possible cause with a fixed rule (dark spot, line-like mark, colour change, ...). The cause is a hint, not a diagnosis:
the models never saw labelled defects. On 218 real defects of bottle, cable and tile the named cause matched the defect
type 60 % of the time on held-out images (36 % for shuffled hints); bottle breaks are mostly called "bright spot".

Any of the 15 MVTec AD categories can be trained (`bash scripts/run_all_categories.sh`); the app lists every trained model.
""")
res = ROOT / "experiments" / "results.csv"
if res.exists():
    df = pd.read_csv(res)
    main = df[(df.experiment.isin(["E1_ae", "E2_coreset_ratio"])) & ((df.coreset_ratio.isna()) | (df.coreset_ratio == 0.10))]
    if len(main):
        st.markdown("#### Benchmark on the locked MVTec AD test set")
        st.dataframe(main[["category", "model", "image_auroc", "pixel_auroc", "aupro", "precision", "recall", "fpr"]]
                     .round(4), hide_index=True, width="stretch")
st.markdown("""
**Limits.** Three MVTec AD categories; thresholds from 41-56 normal validation images, so recall and false-alarm
rates are noisy; latency measured on CPU; severity is a rule, not a learned scale; logical defects (a swapped cable
colour) are hard for patch matching; feedback lowers scores and could hide a real defect if confirmed wrongly.
""")
st.warning(ui.DISCLAIMER)
