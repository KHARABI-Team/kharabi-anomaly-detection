import json
import shutil

import pandas as pd
import streamlit as st

import kharabi_ui as ui
from src import registry

st.title("Models and operator feedback")
rows = []
for info in registry.list_models():
    m = ui.engine().model(info.model_id)
    meta = m.meta
    rows.append(dict(model=info.model_id, product=info.display_name, family=info.family, kind=info.kind,
                     training_images=meta.get("n_train_images"), threshold=round(m.threshold, 4),
                     memory_bank=getattr(m, "base", None).shape[0] if hasattr(m, "base") else None,
                     calibrated=not m.needs_upgrade, feedback_items=m.feedback.count if m.feedback else 0,
                     size_mb=round(info.path.stat().st_size / 2**20, 1), created=meta.get("created", "")))
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

sel = st.selectbox("Model", [r["model"] for r in rows],
                   index=[r["model"] for r in rows].index(ui.ctx()["model_id"]))
info = registry.get(sel)
m = ui.engine().model(sel)
st.json({k: v for k, v in m.meta.items() if isinstance(v, (int, float, str, list, dict)) and k != "fast"} |
        ({"fast": m.fast} if getattr(m, "fast", None) else {}), expanded=False)

if m.feedback is not None:
    st.markdown("#### Feedback log")
    st.caption("Images an operator confirmed as normal, added to the memory bank without retraining. The base "
               "model file never changes; undo removes the most recent addition.")
    if m.feedback.count:
        st.dataframe(pd.DataFrame(m.feedback.log), hide_index=True, width="stretch")
        a, b = st.columns(2)
        if a.button("Undo last feedback", icon=":material/undo:"):
            e = m.undo_feedback()
            st.toast(f"Removed {e['rows_added']} patches")
            st.rerun()
        if b.checkbox("I want to remove all feedback") and b.button("Reset all feedback", type="primary"):
            m.feedback.reset()
            m._cache.clear()
            st.rerun()
    else:
        st.caption("No feedback yet.")

if info.kind == "custom":
    st.markdown("#### Delete taught product")
    if st.checkbox(f"Delete '{info.display_name}' permanently") and st.button("Delete", type="primary"):
        shutil.rmtree(info.path.parent)
        ui.engine().reload()
        st.session_state.pop("product", None)
        st.rerun()
