from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

from predictive_maintenance.data_loader import load_cmapss_file, load_rul, add_test_targets
from predictive_maintenance.features import build_features
from predictive_maintenance.modeling import load_model

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "model.joblib"
DEFAULT_TEST = ROOT / "data" / "CMAPSSData" / "test_FD001.txt"
DEFAULT_RUL = ROOT / "data" / "CMAPSSData" / "RUL_FD001.txt"

st.set_page_config(page_title="Predictive Maintenance AI", layout="wide")
st.title("Predictive Maintenance AI")
st.caption("RUL prediction and engine-health monitoring demo")

if not MODEL_PATH.exists():
    st.warning("No trained model found. Run `python scripts/train.py ...` first.")
    st.stop()

bundle = load_model(MODEL_PATH)
st.metric("Test RMSE", f"{bundle['metrics']['rmse']:.2f}")
col1, col2 = st.columns(2)
with col1:
    st.metric("Test MAE", f"{bundle['metrics']['mae']:.2f}")
with col2:
    st.metric("Test R²", f"{bundle['metrics']['r2']:.3f}")

if not DEFAULT_TEST.exists() or not DEFAULT_RUL.exists():
    st.info("Add NASA C-MAPSS FD001 test files under data/CMAPSSData/ to enable engine-level monitoring.")
    st.subheader("Top model features")
    imp = pd.DataFrame(bundle["permutation_importance"])
    st.bar_chart(imp.set_index("feature").head(12))
    st.stop()

test = load_cmapss_file(DEFAULT_TEST)
test = add_test_targets(test, load_rul(DEFAULT_RUL))
engine_ids = sorted(test.engine_id.unique().tolist())
engine = st.selectbox("Engine", engine_ids)
engine_frame = test[test.engine_id == engine].copy()
pred = bundle["model"].predict(build_features(engine_frame))
current_rul = float(pred[-1])
true_rul = float(engine_frame.rul.iloc[-1])

c1, c2, c3 = st.columns(3)
c1.metric("Predicted current RUL", f"{max(0.0, current_rul):.1f} cycles")
c2.metric("Reference current RUL", f"{true_rul:.1f} cycles")
c3.metric("Absolute error", f"{abs(current_rul - true_rul):.1f}")

plot = pd.DataFrame({"Cycle": engine_frame.cycle, "Predicted RUL": pred, "Reference RUL": engine_frame.rul})
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(plot["Cycle"], plot["Reference RUL"], label="Reference RUL")
ax.plot(plot["Cycle"], plot["Predicted RUL"], label="Predicted RUL")
ax.set_xlabel("Cycle")
ax.set_ylabel("RUL")
ax.set_title(f"Engine {engine}: RUL trajectory")
ax.legend()
st.pyplot(fig)

st.subheader("Top feature signals")
importance = pd.DataFrame(bundle["permutation_importance"])
st.dataframe(importance, use_container_width=True)
