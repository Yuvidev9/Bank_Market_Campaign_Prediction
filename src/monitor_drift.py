"""Data drift monitoring module for production inference tracking.

Compares production inference logs against baseline training data using:
- Kolmogorov-Smirnov (KS) two-sample test for numeric features.
- Chi-Square test for categorical features.

Generates structured JSON metrics, an HTML dashboard,
and a Markdown alert report.
"""

from pathlib import Path
import argparse
import datetime
import json
import os
import sys
import urllib.request

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp


# =============================================================================
# PROJECT PATHS
# =============================================================================

# Resolve paths relative to the project root.
# This works even when Streamlit runs from another working directory.

PROJECT_ROOT = Path(__file__).resolve().parent.parent

REFERENCE_DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "train.csv"
)

RAW_DATA_PATH = (
    PROJECT_ROOT / "data" / "raw" / "bank_marketing.csv"
)

INFERENCE_LOG_PATH = (
    PROJECT_ROOT / "data" / "monitoring" / "inference_logs.csv"
)

REPORTS_DIR = PROJECT_ROOT / "reports"

DRIFT_JSON_PATH = REPORTS_DIR / "drift_report.json"

DRIFT_HTML_PATH = REPORTS_DIR / "drift_report.html"

DRIFT_ALERT_MD_PATH = REPORTS_DIR / "drift_alert.md"


# =============================================================================
# FEATURE DEFINITIONS
# =============================================================================

NUMERIC_FEATURES = [
    "age",
    "balance",
    "day",
    "campaign",
    "pdays",
    "previous",
    "previously_contacted",
]

CATEGORICAL_FEATURES = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "poutcome",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

LOG_COLUMNS = [
    "timestamp",
    "prediction_id",
    *FEATURE_COLUMNS,
    "predicted_class",
    "prob_no",
    "prob_yes",
]


# =============================================================================
# FEATURE ENGINEERING
# =============================================================================

def ensure_engineered_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Ensure deterministic engineered features exist."""

    out = df.copy()

    if (
        "previously_contacted" not in out.columns
        and "pdays" in out.columns
    ):

        out["previously_contacted"] = (
            pd.to_numeric(
                out["pdays"],
                errors="coerce",
            ) != -1
        ).astype(int)

    return out


# =============================================================================
# LOAD REFERENCE DATA
# =============================================================================

def load_reference_data(
    ref_path: Path = REFERENCE_DATA_PATH,
) -> pd.DataFrame:
    """
    Load baseline training data.

    If processed training data is unavailable,
    use the raw bank marketing dataset as a fallback.
    """

    ref_path = Path(ref_path)

    if ref_path.exists():

        df = pd.read_csv(ref_path)

    elif RAW_DATA_PATH.exists():

        df = pd.read_csv(
            RAW_DATA_PATH,
            sep=";",
        )

        # Remove duration because it causes target leakage.

        if "duration" in df.columns:

            df = df.drop(
                columns=["duration"]
            )

        df = (
            df.dropna()
            .drop_duplicates()
            .reset_index(drop=True)
        )

    else:

        raise FileNotFoundError(
            f"Reference dataset not found at {ref_path} "
            f"or {RAW_DATA_PATH}. Run dvc repro first."
        )

    df = ensure_engineered_features(df)

    # Convert numeric columns safely.

    for col in NUMERIC_FEATURES:

        if col in df.columns:

            df[col] = pd.to_numeric(
                df[col],
                errors="coerce",
            )

    # Validate required features.

    missing = [
        col
        for col in FEATURE_COLUMNS
        if col not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Reference data missing required features: {missing}"
        )

    return (
        df[FEATURE_COLUMNS]
        .dropna()
        .copy()
    )


# =============================================================================
# LOAD PRODUCTION INFERENCE LOGS
# =============================================================================

def load_inference_logs(
    log_path: Path = INFERENCE_LOG_PATH,
) -> pd.DataFrame:
    """
    Load production inference logs.

    Returns an empty DataFrame when the log file does not exist
    or cannot be read.
    """

    log_path = Path(log_path)

    if (
        not log_path.exists()
        or log_path.stat().st_size == 0
    ):

        return pd.DataFrame(
            columns=LOG_COLUMNS
        )

    try:

        df = pd.read_csv(log_path)

    except Exception:

        try:

            df = pd.read_csv(
                log_path,
                on_bad_lines="skip",
            )

        except Exception:

            return pd.DataFrame(
                columns=LOG_COLUMNS
            )

    # Add missing columns to maintain a consistent schema.

    for col in LOG_COLUMNS:

        if col not in df.columns:

            df[col] = np.nan

    return df


# =============================================================================
# LOG A SINGLE PRODUCTION INFERENCE
# =============================================================================

def log_inference(
    input_df,
    prediction: str,
    probabilities: dict = None,
    prediction_id: str = None,
    log_path: Path = INFERENCE_LOG_PATH,
):
    """
    Append a single production prediction to the inference log.
    """

    log_path = Path(log_path)

    log_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if isinstance(input_df, pd.DataFrame):

        payload = input_df.iloc[0].to_dict()

    else:

        payload = dict(input_df)

    # Create engineered feature if missing.

    if (
        "previously_contacted" not in payload
        and "pdays" in payload
    ):

        payload["previously_contacted"] = int(
            float(payload["pdays"]) != -1
        )

    # Extract prediction probabilities.

    if isinstance(probabilities, dict):

        prob_no = probabilities.get(
            "no",
            np.nan,
        )

        prob_yes = probabilities.get(
            "yes",
            np.nan,
        )

    elif probabilities is not None:

        arr = np.asarray(
            probabilities
        ).flatten()

        prob_no = (
            float(arr[0])
            if len(arr) >= 2
            else np.nan
        )

        prob_yes = (
            float(arr[1])
            if len(arr) >= 2
            else np.nan
        )

    else:

        prob_no = np.nan
        prob_yes = np.nan

    # Prepare the log record.

    row_data = {

        "timestamp": datetime.datetime.now(
            datetime.timezone.utc
        ).isoformat(),

        "prediction_id": prediction_id or "",

        "predicted_class": str(prediction),

        "prob_no": prob_no,

        "prob_yes": prob_yes,
    }

    for col in FEATURE_COLUMNS:

        row_data[col] = payload.get(
            col,
            np.nan,
        )

    df_row = pd.DataFrame(
        [row_data],
        columns=LOG_COLUMNS,
    )

    # Write the header only when creating a new file.

    header = (
        not log_path.exists()
        or log_path.stat().st_size == 0
    )

    df_row.to_csv(
        log_path,
        mode="a",
        index=False,
        header=header,
    )


# =============================================================================
# GENERATE SAMPLE INFERENCE DATA
# =============================================================================

def generate_sample_inferences(
    n_samples: int = 200,
    drift: bool = False,
    log_path: Path = INFERENCE_LOG_PATH,
) -> pd.DataFrame:
    """
    Generate synthetic inference records for testing only.

    This function is not used by the Streamlit Run Drift Check button.
    """

    log_path = Path(log_path)

    log_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    rng = np.random.RandomState(42)

    if drift:

        # Simulate shifted numeric features.

        age = np.clip(
            rng.normal(66, 8, n_samples).round().astype(int),
            18,
            95,
        )

        balance = np.clip(
            rng.normal(12500, 3500, n_samples).round().astype(int),
            -1000,
            80000,
        )

        day = rng.randint(
            24,
            32,
            size=n_samples,
        )

        campaign = rng.randint(
            6,
            20,
            size=n_samples,
        )

        pdays = rng.randint(
            5,
            90,
            size=n_samples,
        )

        previous = rng.randint(
            3,
            12,
            size=n_samples,
        )

        previously_contacted = np.ones(
            n_samples,
            dtype=int,
        )

        # Simulate shifted categorical features.

        job = rng.choice(
            ["retired", "student", "management"],
            size=n_samples,
            p=[0.5, 0.3, 0.2],
        )

        marital = rng.choice(
            ["divorced", "single", "married"],
            size=n_samples,
            p=[0.5, 0.35, 0.15],
        )

        education = rng.choice(
            ["tertiary", "secondary", "primary"],
            size=n_samples,
            p=[0.7, 0.2, 0.1],
        )

        default = rng.choice(
            ["no", "yes"],
            size=n_samples,
            p=[0.8, 0.2],
        )

        housing = rng.choice(
            ["no", "yes"],
            size=n_samples,
            p=[0.85, 0.15],
        )

        loan = rng.choice(
            ["no", "yes"],
            size=n_samples,
            p=[0.7, 0.3],
        )

        contact = rng.choice(
            ["telephone", "cellular", "unknown"],
            size=n_samples,
            p=[0.6, 0.35, 0.05],
        )

        month = rng.choice(
            ["dec", "oct", "mar", "sep"],
            size=n_samples,
        )

        poutcome = rng.choice(
            ["success", "other", "failure"],
            size=n_samples,
            p=[0.6, 0.25, 0.15],
        )

        predicted_classes = rng.choice(
            ["yes", "no"],
            size=n_samples,
            p=[0.65, 0.35],
        )

    else:

        # Sample from the reference distribution when available.

        try:

            ref_df = load_reference_data()

            sampled = ref_df.sample(
                n=n_samples,
                replace=True,
                random_state=42,
            ).reset_index(drop=True)

            age = sampled["age"].values
            balance = sampled["balance"].values
            day = sampled["day"].values
            campaign = sampled["campaign"].values
            pdays = sampled["pdays"].values
            previous = sampled["previous"].values

            previously_contacted = (
                sampled["previously_contacted"].values
            )

            job = sampled["job"].values
            marital = sampled["marital"].values
            education = sampled["education"].values
            default = sampled["default"].values
            housing = sampled["housing"].values
            loan = sampled["loan"].values
            contact = sampled["contact"].values
            month = sampled["month"].values
            poutcome = sampled["poutcome"].values

        except FileNotFoundError:

            # Fallback synthetic data if reference data is unavailable.

            age = np.clip(
                rng.normal(41, 10, n_samples).round().astype(int),
                18,
                95,
            )

            balance = rng.normal(
                1360,
                2500,
                n_samples,
            ).round().astype(int)

            day = rng.randint(
                1,
                31,
                size=n_samples,
            )

            campaign = rng.randint(
                1,
                5,
                size=n_samples,
            )

            pdays = rng.choice(
                [-1, 90, 180],
                size=n_samples,
                p=[0.82, 0.1, 0.08],
            )

            previous = np.where(
                pdays == -1,
                0,
                rng.randint(1, 4, size=n_samples),
            )

            previously_contacted = (
                pdays != -1
            ).astype(int)

            job = rng.choice(
                [
                    "blue-collar",
                    "management",
                    "technician",
                    "admin.",
                    "services",
                ],
                size=n_samples,
            )

            marital = rng.choice(
                ["married", "single", "divorced"],
                size=n_samples,
                p=[0.6, 0.28, 0.12],
            )

            education = rng.choice(
                ["secondary", "tertiary", "primary", "unknown"],
                size=n_samples,
                p=[0.5, 0.3, 0.15, 0.05],
            )

            default = rng.choice(
                ["no", "yes"],
                size=n_samples,
                p=[0.98, 0.02],
            )

            housing = rng.choice(
                ["yes", "no"],
                size=n_samples,
                p=[0.55, 0.45],
            )

            loan = rng.choice(
                ["no", "yes"],
                size=n_samples,
                p=[0.84, 0.16],
            )

            contact = rng.choice(
                ["cellular", "unknown", "telephone"],
                size=n_samples,
                p=[0.65, 0.28, 0.07],
            )

            month = rng.choice(
                ["may", "jul", "aug", "jun", "nov", "apr"],
                size=n_samples,
            )

            poutcome = rng.choice(
                ["unknown", "failure", "other", "success"],
                size=n_samples,
                p=[0.82, 0.1, 0.04, 0.04],
            )

        predicted_classes = rng.choice(
            ["no", "yes"],
            size=n_samples,
            p=[0.88, 0.12],
        )

    # Generate example prediction probabilities.

    prob_yes = np.where(
        predicted_classes == "yes",
        rng.uniform(0.55, 0.95, n_samples),
        rng.uniform(0.02, 0.35, n_samples),
    ).round(4)

    prob_no = (
        1.0 - prob_yes
    ).round(4)

    base_time = datetime.datetime.now(
        datetime.timezone.utc
    )

    timestamps = [
        (
            base_time
            - datetime.timedelta(minutes=i * 5)
        ).isoformat()
        for i in range(n_samples)
    ]

    pred_ids = [
        f"PRED-SIM-{i + 1:04d}"
        for i in range(n_samples)
    ]

    sample_df = pd.DataFrame({

        "timestamp": timestamps,

        "prediction_id": pred_ids,

        "age": age,

        "balance": balance,

        "day": day,

        "campaign": campaign,

        "pdays": pdays,

        "previous": previous,

        "previously_contacted": previously_contacted,

        "job": job,

        "marital": marital,

        "education": education,

        "default": default,

        "housing": housing,

        "loan": loan,

        "contact": contact,

        "month": month,

        "poutcome": poutcome,

        "predicted_class": predicted_classes,

        "prob_no": prob_no,

        "prob_yes": prob_yes,

    })

    sample_df = sample_df[LOG_COLUMNS]

    sample_df.to_csv(
        log_path,
        index=False,
    )

    return sample_df


# =============================================================================
# NUMERIC FEATURE DRIFT TEST
# =============================================================================

def calculate_numeric_drift(
    reference: pd.Series,
    current: pd.Series,
) -> dict:
    """Calculate numeric feature drift using the KS two-sample test."""

    reference = pd.to_numeric(
        reference,
        errors="coerce",
    ).dropna()

    current = pd.to_numeric(
        current,
        errors="coerce",
    ).dropna()

    if len(reference) < 2 or len(current) < 2:

        return {
            "p_value": 1.0,
            "statistic": 0.0,
            "drift_detected": False,
            "reference_summary": "Insufficient data",
            "current_summary": "Insufficient data",
        }

    result = ks_2samp(
        reference,
        current,
    )

    drift_detected = (
        result.pvalue < 0.05
    )

    reference_summary = (
        f"Mean: {reference.mean():.2f}, "
        f"Std: {reference.std():.2f}"
    )

    current_summary = (
        f"Mean: {current.mean():.2f}, "
        f"Std: {current.std():.2f}"
    )

    return {
        "p_value": float(result.pvalue),
        "statistic": float(result.statistic),
        "drift_detected": bool(drift_detected),
        "reference_summary": reference_summary,
        "current_summary": current_summary,
    }


# =============================================================================
# CATEGORICAL FEATURE DRIFT TEST
# =============================================================================

def calculate_categorical_drift(
    reference: pd.Series,
    current: pd.Series,
) -> dict:
    """Calculate categorical feature drift using the Chi-Square test."""

    reference = reference.fillna(
        "missing"
    ).astype(str)

    current = current.fillna(
        "missing"
    ).astype(str)

    categories = sorted(
        set(reference.unique()).union(
            set(current.unique())
        )
    )

    if len(categories) < 2:

        return {
            "p_value": 1.0,
            "statistic": 0.0,
            "drift_detected": False,
            "reference_summary": "Insufficient categories",
            "current_summary": "Insufficient categories",
        }

    ref_counts = (
        reference.value_counts()
        .reindex(categories, fill_value=0)
    )

    cur_counts = (
        current.value_counts()
        .reindex(categories, fill_value=0)
    )

    contingency_table = np.array([
        ref_counts.values,
        cur_counts.values,
    ])

    try:

        chi2, p_value, _, _ = chi2_contingency(
            contingency_table
        )

    except ValueError:

        chi2 = 0.0
        p_value = 1.0

    drift_detected = (
        p_value < 0.05
    )

    reference_summary = (
        f"Unique: {reference.nunique()}, "
        f"Top: {reference.mode().iloc[0]}"
    )

    current_summary = (
        f"Unique: {current.nunique()}, "
        f"Top: {current.mode().iloc[0]}"
    )

    return {
        "p_value": float(p_value),
        "statistic": float(chi2),
        "drift_detected": bool(drift_detected),
        "reference_summary": reference_summary,
        "current_summary": current_summary,
    }


# =============================================================================
# COMPLETE DRIFT ANALYSIS
# =============================================================================

def analyze_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    dataset_drift_threshold_pct: float = 20.0,
) -> dict:
    """
    Compare reference data and production data.

    Numeric features use KS tests.
    Categorical features use Chi-Square tests.
    """

    reference_df = ensure_engineered_features(
        reference_df
    )

    current_df = ensure_engineered_features(
        current_df
    )

    missing_reference = [
        col
        for col in FEATURE_COLUMNS
        if col not in reference_df.columns
    ]

    missing_current = [
        col
        for col in FEATURE_COLUMNS
        if col not in current_df.columns
    ]

    if missing_reference:

        raise ValueError(
            f"Reference data missing features: {missing_reference}"
        )

    if missing_current:

        raise ValueError(
            f"Production data missing features: {missing_current}"
        )

    reference_df = reference_df[FEATURE_COLUMNS].copy()

    current_df = current_df[FEATURE_COLUMNS].copy()

    if reference_df.empty:

        raise ValueError(
            "Reference dataset is empty."
        )

    if current_df.empty:

        raise ValueError(
            "Production inference dataset is empty."
        )

    feature_results = {}

    # Test numeric features.

    for feature in NUMERIC_FEATURES:

        result = calculate_numeric_drift(
            reference_df[feature],
            current_df[feature],
        )

        feature_results[feature] = {
            "feature_type": "Numeric",
            "test_method": "Kolmogorov-Smirnov",
            **result,
        }

    # Test categorical features.

    for feature in CATEGORICAL_FEATURES:

        result = calculate_categorical_drift(
            reference_df[feature],
            current_df[feature],
        )

        feature_results[feature] = {
            "feature_type": "Categorical",
            "test_method": "Chi-Square",
            **result,
        }

    total_features = len(feature_results)

    drifted_features = sum(
        1
        for result in feature_results.values()
        if result["drift_detected"]
    )

    drift_share_pct = (
        drifted_features / total_features * 100
        if total_features > 0
        else 0.0
    )

    dataset_drift_detected = (
        drift_share_pct >= dataset_drift_threshold_pct
    )

    report = {

        "timestamp": datetime.datetime.now(
            datetime.timezone.utc
        ).isoformat(),

        "dataset_drift_detected": bool(
            dataset_drift_detected
        ),

        "dataset_drift_threshold_pct": float(
            dataset_drift_threshold_pct
        ),

        "drifted_features": int(
            drifted_features
        ),

        "total_features": int(
            total_features
        ),

        "drift_share_pct": round(
            drift_share_pct,
            2,
        ),

        "reference_samples": int(
            len(reference_df)
        ),

        "current_samples": int(
            len(current_df)
        ),

        "features": feature_results,
    }

    return report


# =============================================================================
# HTML REPORT GENERATION
# =============================================================================

def render_html_report(
    report: dict,
    output_path: Path = DRIFT_HTML_PATH,
) -> None:
    """Generate a standalone HTML drift report."""

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if report["dataset_drift_detected"]:

        status_text = "DRIFT DETECTED"

        status_color = "#dc2626"

    else:

        status_text = "DISTRIBUTION HEALTHY"

        status_color = "#16a34a"

    cards_html = ""

    for feat, data in report["features"].items():

        if data["drift_detected"]:

            feat_status = "DRIFT"

            feat_color = "#dc2626"

        else:

            feat_status = "HEALTHY"

            feat_color = "#16a34a"

        cards_html += f"""
        <div style="background: white; border: 1px solid #e2e8f0;
                    border-radius: 10px; padding: 16px; margin-bottom: 12px;">
            <div style="display: flex; justify-content: space-between;
                        align-items: center; margin-bottom: 8px;">
                <div>
                    <strong style="font-size: 16px; color: #1e293b;">
                        {feat}
                    </strong>
                    <span style="margin-left: 8px; font-size: 12px;
                                 color: #64748b;">
                        ({data['feature_type']} · {data['test_method']})
                    </span>
                </div>
                <span style="background: {feat_color}; color: white;
                             padding: 3px 10px; border-radius: 12px;
                             font-weight: bold; font-size: 12px;">
                    {feat_status}
                </span>
            </div>
            <div style="display: grid; grid-template-columns: repeat(4, 1fr);
                        gap: 8px; font-size: 13px; color: #64748b;">
                <div>p-value:
                    <b style="color: #0f172a;">
                        {data['p_value']:.4f}
                    </b>
                </div>
                <div>Statistic:
                    <b style="color: #0f172a;">
                        {data['statistic']:.4f}
                    </b>
                </div>
                <div>Reference:
                    <b style="color: #0f172a;">
                        {data['reference_summary']}
                    </b>
                </div>
                <div>Production:
                    <b style="color: #0f172a;">
                        {data['current_summary']}
                    </b>
                </div>
            </div>
        </div>
        """

    html = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Bank Marketing MLOps - Data Drift Monitoring</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI",
                         Roboto, sans-serif;
            background: #f8fafc;
            margin: 0;
            padding: 24px;
            color: #1e293b;
        }}
        .container {{
            max-width: 960px;
            margin: 0 auto;
        }}
        .header {{
            background: white;
            padding: 24px;
            border-radius: 12px;
            border: 1px solid #e2e8f0;
            margin-bottom: 24px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        }}
        .badge {{
            display: inline-block;
            padding: 6px 14px;
            border-radius: 16px;
            color: white;
            font-weight: bold;
            font-size: 14px;
            background: {status_color};
        }}
        .stats {{
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 16px;
            margin-top: 16px;
        }}
        .stat-card {{
            background: #f1f5f9;
            padding: 12px;
            border-radius: 8px;
            text-align: center;
        }}
        .stat-num {{
            font-size: 20px;
            font-weight: bold;
            color: #0f172a;
        }}
        .stat-label {{
            font-size: 12px;
            color: #64748b;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <div style="display: flex; justify-content: space-between;
                        align-items: center;">
                <div>
                    <h1 style="margin: 0 0 6px 0; font-size: 24px;">
                        🏦 Bank Marketing - Production Data Drift Report
                    </h1>
                    <div style="color: #64748b; font-size: 13px;">
                        Analyzed at: {report['timestamp']}
                    </div>
                </div>
                <div class="badge">{status_text}</div>
            </div>
            <div class="stats">
                <div class="stat-card">
                    <div class="stat-num">
                        {report['reference_samples']}
                    </div>
                    <div class="stat-label">Reference Samples</div>
                </div>
                <div class="stat-card">
                    <div class="stat-num">
                        {report['current_samples']}
                    </div>
                    <div class="stat-label">Production Logs</div>
                </div>
                <div class="stat-card">
                    <div class="stat-num">
                        {report['drifted_features']} /
                        {report['total_features']}
                    </div>
                    <div class="stat-label">Drifted Features</div>
                </div>
                <div class="stat-card">
                    <div class="stat-num">
                        {report['drift_share_pct']}%
                    </div>
                    <div class="stat-label">Drift Share</div>
                </div>
            </div>
        </div>
        <h2 style="font-size: 18px; margin-bottom: 12px;">
            Feature Drift Tests (Kolmogorov-Smirnov &amp; Chi-Square)
        </h2>
        {cards_html}
    </div>
</body>
</html>
"""

    output_path.write_text(
        html,
        encoding="utf-8",
    )


# =============================================================================
# MARKDOWN ALERT REPORT
# =============================================================================

def generate_alert_markdown(
    report: dict,
    output_path: Path = DRIFT_ALERT_MD_PATH,
) -> str:
    """Generate a Markdown incident report."""

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if report["dataset_drift_detected"]:

        drift_header = (
            "🚨 **HIGH PRIORITY: PRODUCTION DATA DRIFT DETECTED**"
        )

    else:

        drift_header = (
            "✅ **PRODUCTION DATA DISTRIBUTION HEALTHY**"
        )

    rows = []

    for feat, data in report["features"].items():

        status = (
            "⚠️ **DRIFT**"
            if data["drift_detected"]
            else "✅ OK"
        )

        rows.append(
            f"| `{feat}` | "
            f"{data['feature_type']} ({data['test_method']}) | "
            f"{status} | "
            f"`{data['p_value']:.4f}` | "
            f"`{data['statistic']:.4f}` | "
            f"`{data['reference_summary']}` | "
            f"`{data['current_summary']}` |"
        )

    table_content = "\n".join(rows)

    if report["dataset_drift_detected"]:

        action_text = (
            "⚠️ **Continuous Training Required:** Production feature "
            "distributions have deviated significantly from the baseline "
            "training distribution. Triggering automatic pipeline "
            "reproduction (`dvc repro`) and quality gate evaluation."
        )

    else:

        action_text = (
            "✅ **No Action Needed:** Production traffic matches the "
            "reference baseline distribution within statistical tolerance."
        )

    md = f"""# {drift_header}

### 📊 Monitoring Summary

- **Evaluation Timestamp:** `{report['timestamp']}`
- **Drifted Features:** **{report['drifted_features']} of {report['total_features']}** ({report['drift_share_pct']}%)
- **Dataset Drift Threshold:** `{report['dataset_drift_threshold_pct']}%`
- **Reference Training Samples:** `{report['reference_samples']}`
- **Production Inference Samples:** `{report['current_samples']}`

### 🔬 Statistical Drift Tests (KS & Chi-Square)

| Feature | Type & Test | Status | p-value | Statistic | Reference | Production |
|---|---|---|---|---|---|---|
{table_content}

---

### ⚙️ Action & Continuous Training Status

{action_text}
"""

    output_path.write_text(
        md,
        encoding="utf-8",
    )

    return md


# =============================================================================
# WEBHOOK ALERT
# =============================================================================

def send_drift_alert(
    report: dict,
    webhook_url: str = None,
) -> bool:
    """Send a webhook alert if drift is detected."""

    if not report.get("dataset_drift_detected"):

        return False

    target_url = (
        webhook_url
        or os.getenv("ALERT_WEBHOOK_URL")
        or os.getenv("SLACK_WEBHOOK_URL")
        or os.getenv("DRIFT_ALERT_WEBHOOK_URL")
    )

    if not target_url:

        print(
            "Note: No ALERT_WEBHOOK_URL configured. "
            "Markdown alert generated at reports/drift_alert.md."
        )

        return False

    payload = {

        "text": (
            "🚨 *[Bank Marketing MLOps Alert] "
            "Production Data Drift Detected!*\n"
            f"• Drifted Features: {report['drifted_features']}/"
            f"{report['total_features']} "
            f"({report['drift_share_pct']}%)\n"
            "• Action: Triggering automated continuous "
            "retraining pipeline (`dvc repro`)."
        )
    }

    data = json.dumps(
        payload
    ).encode("utf-8")

    req = urllib.request.Request(
        target_url,
        data=data,
        headers={
            "Content-Type": "application/json"
        },
    )

    try:

        with urllib.request.urlopen(
            req,
            timeout=10,
        ) as resp:

            print(
                f"Alert successfully delivered to webhook "
                f"(HTTP {resp.status})."
            )

            return True

    except Exception as error:

        print(
            f"Warning: Failed to deliver alert to webhook: {error}"
        )

        return False


# =============================================================================
# COMMAND-LINE EXECUTION
# =============================================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Check production data drift against baseline training data."
        )
    )

    parser.add_argument(
        "--reference",
        type=Path,
        default=REFERENCE_DATA_PATH,
        help="Path to reference training CSV.",
    )

    parser.add_argument(
        "--logs",
        type=Path,
        default=INFERENCE_LOG_PATH,
        help="Path to production inference logs CSV.",
    )

    parser.add_argument(
        "--generate-sample-data",
        action="store_true",
        help="Generate synthetic inference logs if empty.",
    )

    parser.add_argument(
        "--simulate-drift",
        action="store_true",
        help="Simulate drifted traffic for demonstration.",
    )

    parser.add_argument(
        "--fail-on-drift",
        action="store_true",
        help="Exit with code 1 if dataset drift is detected.",
    )

    parser.add_argument(
        "--webhook-url",
        type=str,
        default=None,
        help="Optional Slack/Discord webhook URL for alerts.",
    )

    args = parser.parse_args()

    # Load reference dataset.

    ref_df = load_reference_data(
        args.reference
    )

    # Load production logs.

    logs_df = load_inference_logs(
        args.logs
    )

    # Sample generation is only for explicit CLI testing.
    # The Streamlit monitoring button does not call this function.

    if (
        args.generate_sample_data
        or args.simulate_drift
    ):

        logs_df = generate_sample_inferences(
            n_samples=200,
            drift=args.simulate_drift,
            log_path=args.logs,
        )

    elif len(logs_df) < 5:

        print(
            f"Inference log file {args.logs} is empty "
            "or has fewer than 5 entries."
        )

        print(
            "Add real production predictions or use "
            "--generate-sample-data for a test."
        )

        sys.exit(1)

    # Run drift analysis.

    report = analyze_drift(
        ref_df,
        logs_df,
    )

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Save JSON report.

    with open(
        DRIFT_JSON_PATH,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            report,
            f,
            indent=4,
        )

    # Generate HTML and Markdown reports.

    render_html_report(
        report,
        DRIFT_HTML_PATH,
    )

    generate_alert_markdown(
        report,
        DRIFT_ALERT_MD_PATH,
    )

    # Send webhook alert when drift is detected.

    if report["dataset_drift_detected"]:

        send_drift_alert(
            report,
            webhook_url=args.webhook_url,
        )

    # Display summary.

    print(
        "\n=== Data Drift Monitoring Report ==="
    )

    if report["dataset_drift_detected"]:

        print(
            "Status: DRIFT DETECTED ⚠️"
        )

    else:

        print(
            "Status: DISTRIBUTION HEALTHY ✅"
        )

    print(
        f"Drifted features: {report['drifted_features']} / "
        f"{report['total_features']} "
        f"({report['drift_share_pct']}%)"
    )

    for feat, data in report["features"].items():

        flag = (
            "DRIFT"
            if data["drift_detected"]
            else "OK"
        )

        print(
            f"  - {feat:20s} "
            f"[{data['feature_type']:11s}]: "
            f"[{flag:5s}] "
            f"p-val={data['p_value']:.4f}, "
            f"stat={data['statistic']:.4f}"
        )

    print(
        f"\nSaved JSON report: {DRIFT_JSON_PATH}"
    )

    print(
        f"Saved HTML report: {DRIFT_HTML_PATH}"
    )

    print(
        f"Saved Alert Markdown: {DRIFT_ALERT_MD_PATH}"
    )

    if (
        args.fail_on_drift
        and report["dataset_drift_detected"]
    ):

        print(
            "\nQuality Gate Error: "
            "Production data drift exceeds threshold!"
        )

        sys.exit(1)


# =============================================================================
# SCRIPT ENTRY POINT
# =============================================================================

if __name__ == "__main__":

    main()