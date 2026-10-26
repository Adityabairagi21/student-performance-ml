"""
Basic automated checks. Run from the project root:
    python -m pytest -q
The last two tests need the trained model (run src/train_model.py first).
"""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import FEATURES, METADATA_PATH, MODEL_PATH, TARGET  # noqa: E402
from src.data_utils import clean_data, load_clean_data, validate_inputs  # noqa: E402

VALID_STUDENT = {"G1": 12, "G2": 13, "studytime": 2, "absences": 4, "failures": 0,
                 "age": 17, "Medu": 3, "goout": 3, "Dalc": 1,
                 "higher": "yes", "schoolsup": "no", "internet": "yes"}


def test_clean_data_has_no_missing_target_or_zero_grades():
    df, report = load_clean_data()
    assert df[TARGET].notna().all()
    assert (df[TARGET] > 0).all()
    assert report["rows_clean"] == len(df)
    assert set(FEATURES).issubset(df.columns)


def test_clean_data_handles_bad_values():
    raw = pd.DataFrame([{**VALID_STUDENT, "G3": 14},
                        {**VALID_STUDENT, "G1": 99, "higher": " YES ", "G3": 12},
                        {**VALID_STUDENT, "G3": None}])
    df, report = clean_data(raw)
    assert len(df) == 2                       # missing target dropped
    assert pd.isna(df.loc[1, "G1"])           # out-of-range -> missing (imputed later)
    assert df.loc[1, "higher"] == "yes"       # whitespace / case normalised
    assert report["out_of_range_values_set_to_missing"] == 1


def test_validate_inputs():
    assert validate_inputs(VALID_STUDENT) == []
    assert validate_inputs({**VALID_STUDENT, "G2": 25})          # out of range
    assert validate_inputs({**VALID_STUDENT, "higher": "maybe"})  # bad category
    assert validate_inputs({**VALID_STUDENT, "age": 16.5})        # not whole
    assert validate_inputs({k: v for k, v in VALID_STUDENT.items() if k != "G1"})  # missing


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="model not trained yet")
def test_saved_model_predicts_reasonable_values():
    model = joblib.load(MODEL_PATH)
    weak = {**VALID_STUDENT, "G1": 6, "G2": 6, "failures": 2}
    strong = {**VALID_STUDENT, "G1": 18, "G2": 18}
    preds = model.predict(pd.DataFrame([weak, strong])[FEATURES])
    assert all(-2 <= p <= 22 for p in preds)
    assert preds[1] > preds[0]  # better earlier grades -> higher predicted grade


@pytest.mark.skipif(not METADATA_PATH.exists(), reason="model not trained yet")
def test_metadata_matches_config():
    meta = json.loads(METADATA_PATH.read_text())
    assert meta["features"] == FEATURES
    assert meta["metrics"]["Model"] == meta["model_name"]


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="model not trained yet")
def test_streamlit_app_predicts():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception
    at.button[0].click().run()  # the form's "Predict final grade" button
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert "Final grade (G3)" in labels
    value = next(m.value for m in at.metric if m.label == "Final grade (G3)")
    assert 0 <= float(value.split("/")[0]) <= 20
