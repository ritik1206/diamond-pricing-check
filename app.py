import joblib, numpy as np, pandas as pd, requests, streamlit as st

b = joblib.load("price_model.joblib")
cuts = ["Fair", "Good", "Very Good", "Premium", "Ideal"]
colors = ["J", "I", "H", "G", "F", "E", "D"]
clarities = ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]

@st.cache_data(ttl=3600)
def get_rate():
    r = requests.get("https://api.frankfurter.dev/v1/latest",
                     params={"base": "USD", "symbols": "INR"}, timeout=10)
    r.raise_for_status()
    return r.json()["rates"]["INR"]

st.title("Diamond Pricing Check")
st.caption("Demo on an old public dataset, not current market prices")
carat = st.number_input("Carat", 0.20, 3.00, 1.00, 0.01)
cut = st.selectbox("Cut", cuts, index=4)
color = st.selectbox("Colour", colors, index=3)
clarity = st.selectbox("Clarity", clarities, index=3)
quote = st.number_input("Quoted price (USD)", 1.0, value=5000.0)

try:
    rate = get_rate()
except Exception:
    st.warning("Live rate unavailable. Enter it manually.")
    rate = st.number_input("USD to INR", 1.0, value=85.0)

if st.button("Check price"):
    X = pd.DataFrame([{"log_carat": np.log(carat), "cut": cuts.index(cut),
        "color": colors.index(color), "clarity": clarities.index(clarity)}])
    p = b["model"].predict(X)[0]
    est, lo, hi = np.exp([p, p + b["low"], p + b["high"]])
    st.metric("Estimated price", f"${est:,.0f}", f"₹{est * rate:,.0f}",
              delta_color="off")
    st.write(f"Typical range: ${lo:,.0f} to ${hi:,.0f}")
    if quote < lo:
        st.warning("Below range: check this stone")
    elif quote > hi:
        st.warning("Above range: check this stone")
    else:
        st.success("Within range")
