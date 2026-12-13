import json

import joblib
import streamlit as st

import train
from src.model import METRICS_PATH, MODEL_PATH, MODEL_VERSION, REGION, SEX, predict_charges

st.set_page_config(page_title="Medical Insurance Cost Estimator", page_icon="🩺", layout="centered")

st.markdown("""
<style>
.card{border-radius:14px;padding:1.5rem 1.8rem;margin:1.2rem 0 .6rem 0;color:#fff;
      background:linear-gradient(135deg,#0f766e,#14b8a6)}
.card .big{font-size:2.8rem;font-weight:700;line-height:1.15}
.card .sub{opacity:.95}
.note{color:#667;font-size:.88rem}
</style>
""", unsafe_allow_html=True)


def is_current():
    """True only if the saved model and metrics were produced by this version of the code."""
    try:
        return (MODEL_PATH.exists()
                and json.loads(METRICS_PATH.read_text()).get("version") == MODEL_VERSION)
    except (OSError, ValueError):
        return False


@st.cache_resource
def get_model():
    if not is_current():
        with st.spinner("Getting things ready for the first time (about a minute)..."):
            train.main()
    return joblib.load(MODEL_PATH)


@st.cache_data
def get_info():
    return json.loads(METRICS_PATH.read_text())


def bmi_label(b):
    return "underweight" if b < 18.5 else "a healthy weight" if b < 25 else "overweight" if b < 30 else "obese"


model, info = get_model(), get_info()
stats = info["feature_stats"]

st.title("🩺 Medical Insurance Cost Estimator")
st.write("Enter a person's details to estimate their yearly medical insurance charges.")

with st.form("form"):
    c1, c2 = st.columns(2)
    age = c1.number_input("Age (years)", 18, 100, 35, 1)
    sex = c2.selectbox("Sex", SEX, format_func=str.capitalize)
    height = c1.number_input("Height (cm)", 120.0, 220.0, 170.0, 1.0, format="%.0f")
    weight = c2.number_input("Weight (kg)", 30.0, 250.0, 70.0, 1.0, format="%.0f")
    children = c1.number_input("Children covered", 0, 10, 0, 1)
    region = c2.selectbox("US region", REGION, format_func=str.capitalize)
    smoker = st.radio("Smoker?", ["No", "Yes"], horizontal=True)
    go = st.form_submit_button("Estimate cost", type="primary")

if go:
    bmi = weight / (height / 100) ** 2
    out = [n for n, k, v in (("age", "age", age), ("BMI", "bmi", bmi), ("children", "children", children))
           if not stats[k]["min"] <= v <= stats[k]["max"]]
    if out:
        st.warning("These values are outside the range of the people the model has seen ("
                   + ", ".join(out) + "), so the estimate is less reliable.")
    cost = predict_charges(model, {"age": age, "sex": sex, "bmi": bmi, "children": children,
                                   "smoker": smoker.lower(), "region": region})
    mae = info["mae_by_smoker"][smoker.lower()]
    st.markdown(f'<div class="card"><div class="sub">Estimated yearly charges</div>'
                f'<div class="big">${cost:,.0f}</div>'
                f'<div class="sub">typical error about ${mae:,.0f} for {'smokers' if smoker == 'Yes' else 'non-smokers'} · BMI {bmi:.1f}, '
                f'{bmi_label(bmi)}</div></div>', unsafe_allow_html=True)
    st.markdown(f'<p class="note">Based on {info["rows"]:,} insured people from a public US sample. '
                f'An estimate for illustration, not a quote.</p>', unsafe_allow_html=True)
