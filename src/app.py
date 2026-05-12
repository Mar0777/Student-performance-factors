"""Simple Streamlit frontend for Exam Score prediction."""
import os, json, joblib
import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")

st.set_page_config(page_title="Exam Score Predictor", page_icon="🎓")
st.title("🎓 Student Exam Score Predictor")
st.caption("University ML project — Linear Regression & Random Forest")

@st.cache_resource
def load():
    with open(os.path.join(MODELS, "schema.json")) as f:
        schema = json.load(f)
    models = {
        "Linear Regression": joblib.load(os.path.join(MODELS, "linear_regression.joblib")),
        "Random Forest": joblib.load(os.path.join(MODELS, "random_forest.joblib")),
    }
    return schema, models

schema, models = load()

choice = st.sidebar.selectbox("Model", list(models.keys()))

st.subheader("Enter student information")
inputs = {}
cols = st.columns(2)
i = 0
for name, info in schema["numeric"].items():
    with cols[i % 2]:
        inputs[name] = st.number_input(name, value=float(info["median"]),
                                       min_value=float(info["min"]),
                                       max_value=float(info["max"]))
    i += 1
for name, opts in schema["categorical"].items():
    with cols[i % 2]:
        inputs[name] = st.selectbox(name, opts)
    i += 1

if st.button("Predict Exam Score", type="primary"):
    X = pd.DataFrame([inputs])
    pred = models[choice].predict(X)[0]
    st.success(f"Predicted **{schema['target']}** = {pred:.2f}")
