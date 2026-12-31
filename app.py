
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Diamond Pricing Check", page_icon="💎")

MODEL_PATH = os.path.join(os.path.dirname(__file__), "price_model.joblib")

@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)

try:
    bundle = load_bundle()
except Exception as exc:
    st.error(f"Could not load model: {exc}")
    st.stop()

cuts = ["Fair", "Good", "Very Good", "Premium", "Ideal"]
colors = ["J", "I", "H", "G", "F", "E", "D"]
clarities = ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]

st.title("💎 Diamond Pricing Check")
st.caption(
    "Educational estimate based on an older public dataset; "
    "not a current market appraisal."
)

with st.form("diamond_form"):
    carat = st.number_input("Carat", 0.20, 3.00, 1.00, 0.01)
    cut = st.selectbox("Cut", cuts, index=4)
    color = st.selectbox("Colour", colors, index=3)
    clarity = st.selectbox("Clarity", clarities, index=3)

    st.subheader("Measurements (mm)")
    c1, c2, c3 = st.columns(3)
    with c1:
        x = st.number_input("Length x", 0.1, 15.0, 6.40, 0.01)
    with c2:
        y = st.number_input("Width y", 0.1, 15.0, 6.40, 0.01)
    with c3:
        z = st.number_input("Height z", 0.1, 15.0, 3.96, 0.01)

    table = st.number_input("Table (%)", 43.0, 95.0, 57.0, 0.5)
    quote = st.number_input("Quoted price (USD)", min_value=1.0, value=5000.0)
    submitted = st.form_submit_button("Estimate price")

if submitted:
    depth = 200.0 * z / (x + y)
    row = {
        "log_carat": np.log(carat),
        "cut": cuts.index(cut),
        "color": colors.index(color),
        "clarity": clarities.index(clarity),
        "depth": depth,
        "table": table,
        "x": x,
        "y": y,
        "z": z
    }

    features = pd.DataFrame([row])[bundle["cols"]]
    log_estimate = float(bundle["model"].predict(features)[0])

    estimate = float(np.exp(log_estimate))
    lower = float(np.exp(log_estimate + bundle["low"]))
    upper = float(np.exp(log_estimate + bundle["high"]))

    st.metric("Estimated dataset price", f"${estimate:,.0f}")
    st.write(f"Empirical typical-error range: **${lower:,.0f} – ${upper:,.0f}**")
    st.caption(f"Calculated depth: {depth:.1f}%")

    if quote < lower:
        st.warning("Quote is below the model's empirical range. Check the stone and quote.")
    elif quote > upper:
        st.warning("Quote is above the model's empirical range. Check the stone and quote.")
    else:
        st.info("Quote falls within the model's empirical range.")

    st.caption(
        "The range is based on training residuals, not a guaranteed confidence "
        "interval. Certification, shape, fluorescence, seller and market "
        "conditions can materially affect real prices."
    )
