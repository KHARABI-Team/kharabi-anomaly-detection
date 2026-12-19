"""KHARABI inspection system. Run: streamlit run app/app.py"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
if sys.platform == "darwin":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import streamlit as st

st.set_page_config(page_title="KHARABI inspection", page_icon=":material/biotech:", layout="wide")

import kharabi_ui as ui  # noqa: E402

pages = {
    "Inspect": [
        st.Page("views/inspect.py", title="Inspect an image", icon=":material/search:", default=True),
        st.Page("views/batch.py", title="Batch inspection + PDF", icon=":material/inventory_2:"),
        st.Page("views/live.py", title="Live inspection", icon=":material/videocam:"),
    ],
    "Learn": [
        st.Page("views/teach.py", title="Teach a new product", icon=":material/school:"),
        st.Page("views/models.py", title="Models and feedback", icon=":material/tune:"),
    ],
    "Monitor": [st.Page("views/dashboard.py", title="Dashboard", icon=":material/monitoring:")],
    "About": [st.Page("views/about.py", title="Method and limits", icon=":material/info:")],
}
page = st.navigation(pages)
ui.sidebar()
page.run()
