"""
Streamlit web app: predict a student's final grade with the saved model.

Run from the project root (after training the model once):
    streamlit run app.py
"""
import json

import joblib
import pandas as pd
import streamlit as st

from src.config import FEATURES, METADATA_PATH, MODEL_PATH, STUDYTIME_LABELS, VALID_RANGES
from src.data_utils import validate_inputs

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓", layout="centered")


# ---------------------------------------------------------------------------
# Load the trained model once and cache it (no retraining on every click)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text()) if METADATA_PATH.exists() else {}
    return model, metadata


try:
    model, metadata = load_model()
except FileNotFoundError:
    st.error("Trained model not found. Run `python src/train_model.py` first, then reload this page.")
    st.stop()
except Exception as err:  # corrupted file, version mismatch, ...
    st.error(f"Could not load the model: {err}")
    st.stop()


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("🎓 Student Performance Predictor")
st.write(
    "Estimate a student's **final grade (G3, on a 0-20 scale)** from their earlier "
    "grades, study habits, attendance and background."
)

metrics = metadata.get("metrics", {})
if metrics:
    st.caption(f"Model: **{metadata.get('model_name', '-')}**, selected by 5-fold cross-validation")
    c1, c2 = st.columns(2)
    c1.metric("Average error on test students (MAE)", f"{metrics['Test MAE']:.2f} pts")
    c2.metric("Variance explained on test students (R²)", f"{metrics['Test R2']:.3f}")

# ---------------------------------------------------------------------------
# Input form
# ---------------------------------------------------------------------------
lo, hi = VALID_RANGES["G1"]
with st.form("student_form"):
    st.subheader("Academic record")
    col1, col2 = st.columns(2)
    g1 = col1.number_input("First-period grade (G1)", lo, hi, 12, step=1,
                           help="Grade in the first period, 0-20")
    g2 = col2.number_input("Second-period grade (G2)", lo, hi, 12, step=1,
                           help="Grade in the second period, 0-20")
    failures = col1.number_input("Past class failures", *VALID_RANGES["failures"], 0, step=1,
                                 help="Number of past class failures (enter 3 for 3 or more)")
    absences = col2.number_input("Number of school absences", *VALID_RANGES["absences"], 2, step=1)

    st.subheader("Study habits")
    col1, col2 = st.columns(2)
    studytime = col1.selectbox("Weekly study time", options=list(STUDYTIME_LABELS),
                               format_func=STUDYTIME_LABELS.get, index=1)
    schoolsup = col2.radio("Receives extra school support?", ["no", "yes"], horizontal=True)
    higher = col1.radio("Wants to pursue higher education?", ["yes", "no"], horizontal=True)
    internet = col2.radio("Internet access at home?", ["yes", "no"], horizontal=True)

    st.subheader("Background & lifestyle")
    col1, col2 = st.columns(2)
    age = col1.number_input("Age", *VALID_RANGES["age"], 17, step=1)
    medu = col2.selectbox(
        "Mother's education", options=[0, 1, 2, 3, 4], index=2,
        format_func={0: "None", 1: "Primary (up to 4th grade)", 2: "5th to 9th grade",
                     3: "Secondary", 4: "Higher education"}.get)
    goout = col1.slider("Going out with friends (1 = very low, 5 = very high)", 1, 5, 3)
    dalc = col2.slider("Workday alcohol use (1 = very low, 5 = very high)", 1, 5, 1)

    submitted = st.form_submit_button("Predict final grade", type="primary",
                                      use_container_width=True)

# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
if submitted:
    values = {"G1": g1, "G2": g2, "studytime": studytime, "absences": absences,
              "failures": failures, "age": age, "Medu": medu, "goout": goout,
              "Dalc": dalc, "higher": higher, "schoolsup": schoolsup, "internet": internet}

    errors = validate_inputs(values)
    if errors:
        for e in errors:
            st.error(e)
    else:
        row = pd.DataFrame([values])[FEATURES]  # same column order as training
        try:
            raw = float(model.predict(row)[0])
        except Exception as err:
            st.error(f"Prediction failed: {err}")
            st.stop()

        pred = min(max(raw, 0.0), 20.0)  # keep the estimate on the 0-20 scale
        mae = metrics.get("Test MAE")

        st.divider()
        st.subheader("Predicted final grade")
        c1, c2 = st.columns(2)
        c1.metric("Final grade (G3)", f"{pred:.1f} / 20")
        c2.metric("As a percentage", f"{pred / 20 * 100:.0f}%")
        st.progress(pred / 20)

        if mae:
            st.caption(f"On unseen test students this model was off by about "
                       f"±{mae:.1f} points on average (MAE).")
        if pred < 10:
            st.warning("A grade below 10/20 is a fail in the Portuguese system. "
                       "This student may benefit from extra support.")
        else:
            st.success("This estimate is a pass (10/20 or above).")
        if abs(g1 - g2) >= 8:
            st.info("G1 and G2 differ a lot; unusual inputs make the estimate less reliable.")

n_students = metadata.get("cleaning_report", {}).get("rows_clean", "about 630")
st.divider()
st.caption(
    f"**Disclaimer:** this is a statistical estimate from a model built on {n_students} secondary-school "
    "students in Portugal (UCI Student Performance dataset, 2005-2006). It is not a guarantee of "
    "actual academic performance and should not be used on its own to make decisions about a "
    "student. It cannot predict whether a student will drop out or miss the final exam."
)
