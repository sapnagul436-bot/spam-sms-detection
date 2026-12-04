"""Streamlit interface for the spam detector."""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.predict import load_model, predict_message  # noqa: E402
from src.train import MODEL_PATH, REPORTS  # noqa: E402

st.set_page_config(page_title="Spam SMS Detection", page_icon="📩")
st.title("📩 Spam SMS Detection")

if not MODEL_PATH.exists():
    st.error("No trained model found. Run `python -m src.train` first.")
    st.stop()

bundle = st.cache_resource(load_model)()
st.caption(f"Model: {bundle['name']} with TF-IDF features")

classify, performance = st.tabs(["Classify", "Model performance"])

with classify:
    message = st.text_area("SMS message", height=140, placeholder="Paste a message here")
    if st.button("Check message", type="primary"):
        if not message.strip():
            st.warning("Enter a message first.")
        else:
            result = predict_message(bundle, message)
            if result["label"] == "spam":
                st.error("This message looks like **spam**.")
            else:
                st.success("This message looks **legitimate (ham)**.")
            if result["spam_probability"] is not None:
                st.metric("Estimated spam probability", f"{result['spam_probability']:.1%}")

with performance:
    table = REPORTS / "model_comparison.csv"
    if table.exists():
        st.dataframe(pd.read_csv(table), hide_index=True)
    for name in ("confusion_matrix.png", "roc_curves.png"):
        if (REPORTS / name).exists():
            st.image(str(REPORTS / name))
