import numpy as np
import pandas as pd

from src.monitor_drift import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    analyze_drift,
    generate_alert_markdown,
    log_inference,
    send_drift_alert,
)


def _create_synthetic_dataset(n=200, shift=False):
    rng = np.random.RandomState(42 if not shift else 99)
    data = {}
    for col in NUMERIC_FEATURES:
        if col == "previously_contacted":
            data[col] = np.ones(n, dtype=int) if shift else np.zeros(n, dtype=int)
        elif shift:
            data[col] = rng.normal(50.0, 2.0, n)
        else:
            data[col] = rng.normal(10.0, 2.0, n)

    for col in CATEGORICAL_FEATURES:
        if shift:
            data[col] = rng.choice(["cat_x", "cat_y"], size=n, p=[0.95, 0.05])
        else:
            data[col] = rng.choice(["cat_a", "cat_b"], size=n, p=[0.5, 0.5])

    return pd.DataFrame(data, columns=FEATURE_COLUMNS)


def test_log_inference_writes_record(tmp_path):
    """Verify that logging inference appends a valid structured record."""
    test_log = tmp_path / "test_logs.csv"
    input_sample = pd.DataFrame([{
        "age": 35,
        "balance": 1200,
        "day": 15,
        "campaign": 1,
        "pdays": -1,
        "previous": 0,
        "previously_contacted": 0,
        "job": "admin.",
        "marital": "married",
        "education": "tertiary",
        "default": "no",
        "housing": "yes",
        "loan": "no",
        "contact": "cellular",
        "month": "may",
        "poutcome": "unknown",
    }], columns=FEATURE_COLUMNS)

    log_inference(
        input_sample,
        "yes",
        {"no": 0.25, "yes": 0.75},
        prediction_id="PRED-TEST001",
        log_path=test_log,
    )

    assert test_log.exists()
    logged_df = pd.read_csv(test_log)
    assert len(logged_df) == 1
    assert logged_df.iloc[0]["predicted_class"] == "yes"
    assert logged_df.iloc[0]["prediction_id"] == "PRED-TEST001"
    assert "timestamp" in logged_df.columns
    assert logged_df.iloc[0]["prob_yes"] == 0.75


def test_analyze_drift_no_drift_when_identical():
    """Verify that identical distributions report no drift."""
    ref_df = _create_synthetic_dataset(n=150, shift=False)
    curr_df = ref_df.copy()

    report = analyze_drift(ref_df, curr_df)
    assert report["dataset_drift_detected"] is False
    assert report["drifted_features"] == 0
    assert report["drift_share_pct"] == 0.0


def test_analyze_drift_detects_distribution_shift():
    """Verify that significant shifts are detected by KS and Chi-Square tests."""
    ref_df = _create_synthetic_dataset(n=150, shift=False)
    curr_df = _create_synthetic_dataset(n=150, shift=True)

    report = analyze_drift(ref_df, curr_df)
    assert report["dataset_drift_detected"] is True
    assert report["drifted_features"] >= len(FEATURE_COLUMNS) - 1


def test_generate_alert_markdown_creates_valid_report(tmp_path):
    """Verify that alert markdown is written with all tables and headers."""
    alert_path = tmp_path / "test_alert.md"
    ref_df = _create_synthetic_dataset(n=150, shift=False)
    curr_df = _create_synthetic_dataset(n=150, shift=True)

    report = analyze_drift(ref_df, curr_df)
    md_text = generate_alert_markdown(report, output_path=alert_path)

    assert alert_path.exists()
    assert "DATA DRIFT DETECTED" in md_text
    assert "Continuous Training Required" in md_text
    assert "KS & Chi-Square" in md_text


def test_send_drift_alert_graceful_without_webhook(monkeypatch):
    """Verify send_drift_alert handles missing webhook without crashing."""
    monkeypatch.delenv("ALERT_WEBHOOK_URL", raising=False)
    monkeypatch.delenv("SLACK_WEBHOOK_URL", raising=False)
    monkeypatch.delenv("DRIFT_ALERT_WEBHOOK_URL", raising=False)
    report = {"dataset_drift_detected": True, "drifted_features": 12, "total_features": 16, "drift_share_pct": 75.0}
    result = send_drift_alert(report, webhook_url=None)
    assert result is False
