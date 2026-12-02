from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest

from src.monitor_drift import FEATURE_COLUMNS

MODEL_PATH = Path("models/model.pkl")
VALID_CLASSES = {"no", "yes"}


@pytest.fixture(scope="module")
def model():
    assert MODEL_PATH.exists(), f"Champion model not found at {MODEL_PATH}"
    return joblib.load(MODEL_PATH)


def _sample_customer(age=35, balance=1000, pdays=-1, job="admin."):
    return {
        "age": age,
        "balance": balance,
        "day": 15,
        "campaign": 1,
        "pdays": pdays,
        "previous": 0 if pdays == -1 else 2,
        "previously_contacted": int(pdays != -1),
        "job": job,
        "marital": "married",
        "education": "tertiary",
        "default": "no",
        "housing": "yes",
        "loan": "no",
        "contact": "cellular",
        "month": "may",
        "poutcome": "unknown" if pdays == -1 else "success",
    }


def test_model_pipeline_structure(model):
    """Ensure the champion is a Pipeline with Preprocessor and Model stages."""
    assert hasattr(model, "steps"), "Model should be a scikit-learn Pipeline"
    step_names = [name for name, _ in model.steps]
    assert "Preprocessor" in step_names, "Pipeline missing 'Preprocessor' stage"
    assert "Model" in step_names, "Pipeline missing 'Model' stage"


def test_single_row_inference(model):
    """Test inference on a typical customer profile."""
    sample = pd.DataFrame([_sample_customer()], columns=FEATURE_COLUMNS)
    pred = model.predict(sample)
    assert len(pred) == 1
    assert str(pred[0]) in VALID_CLASSES


def test_batch_inference_and_probabilities(model):
    """Test batch inference and verify probability distributions sum to ~1.0."""
    batch = pd.DataFrame(
        [
            _sample_customer(age=30, balance=500, pdays=-1, job="blue-collar"),
            _sample_customer(age=45, balance=4500, pdays=90, job="management"),
            _sample_customer(age=64, balance=8200, pdays=30, job="retired"),
        ],
        columns=FEATURE_COLUMNS,
    )

    preds = model.predict(batch)
    assert len(preds) == 3
    for p in preds:
        assert str(p) in VALID_CLASSES

    if hasattr(model, "predict_proba"):
        probas = model.predict_proba(batch)
        assert probas.shape == (3, 2)
        for row in probas:
            assert np.all(row >= 0.0)
            assert np.all(row <= 1.0)
            assert np.isclose(np.sum(row), 1.0, atol=1e-5)


def test_prediction_determinism(model):
    """Ensure identical inputs yield identical outputs (deterministic)."""
    sample = pd.DataFrame([_sample_customer()], columns=FEATURE_COLUMNS)
    pred_1 = model.predict(sample)[0]
    pred_2 = model.predict(sample)[0]
    assert pred_1 == pred_2
