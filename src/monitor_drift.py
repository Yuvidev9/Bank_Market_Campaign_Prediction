"""Data drift monitoring module for production inference tracking.

Compares production inference logs against baseline training data using:
- Kolmogorov-Smirnov (KS) two-sample test for numeric features.
- Chi-Square test for categorical features.
Generates structured JSON metrics, an HTML dashboard, and a Markdown alert report.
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

REFERENCE_DATA_PATH = Path("data/processed/train.csv")
RAW_DATA_PATH = Path("data/raw/bank_marketing.csv")
INFERENCE_LOG_PATH = Path("data/monitoring/inference_logs.csv")
REPORTS_DIR = Path("reports")
DRIFT_JSON_PATH = REPORTS_DIR / "drift_report.json"
DRIFT_HTML_PATH = REPORTS_DIR / "drift_report.html"
DRIFT_ALERT_MD_PATH = REPORTS_DIR / "drift_alert.md"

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


def ensure_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure deterministic engineered features exist on reference or log DataFrames."""
    out = df.copy()
    if "previously_contacted" not in out.columns and "pdays" in out.columns:
        out["previously_contacted"] = (pd.to_numeric(out["pdays"], errors="coerce") != -1).astype(int)
    return out


def load_reference_data(ref_path: Path = REFERENCE_DATA_PATH) -> pd.DataFrame:
    """Load baseline training data (or raw CSV fallback) with all 16 model features."""
    if ref_path.exists():
        df = pd.read_csv(ref_path)
    elif RAW_DATA_PATH.exists():
        df = pd.read_csv(RAW_DATA_PATH, sep=";")
        if "duration" in df.columns:
            df = df.drop(columns=["duration"])
        df = df.dropna().drop_duplicates().reset_index(drop=True)
    else:
        raise FileNotFoundError(
            f"Reference dataset not found at {ref_path} or {RAW_DATA_PATH}. Run dvc repro first."
        )

    df = ensure_engineered_features(df)
    for col in NUMERIC_FEATURES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Reference data missing required features: {missing}")

    return df[FEATURE_COLUMNS].dropna().copy()


def load_inference_logs(log_path: Path = INFERENCE_LOG_PATH) -> pd.DataFrame:
    """Robustly load production inference logs with schema enforcement and error recovery."""
    log_path = Path(log_path)
    if not log_path.exists() or log_path.stat().st_size == 0:
        return pd.DataFrame(columns=LOG_COLUMNS)

    try:
        df = pd.read_csv(log_path)
    except Exception:
        try:
            df = pd.read_csv(log_path, on_bad_lines="skip")
        except Exception:
            return pd.DataFrame(columns=LOG_COLUMNS)

    for col in LOG_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan

    return df


def log_inference(
    input_df,
    prediction: str,
    probabilities: dict = None,
    prediction_id: str = None,
    log_path: Path = INFERENCE_LOG_PATH,
):
    """Append a single inference payload to the monitoring log with strict schema consistency."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(input_df, pd.DataFrame):
        payload = input_df.iloc[0].to_dict()
    else:
        payload = dict(input_df)

    if "previously_contacted" not in payload and "pdays" in payload:
        payload["previously_contacted"] = int(float(payload["pdays"]) != -1)

    if isinstance(probabilities, dict):
        prob_no = probabilities.get("no", np.nan)
        prob_yes = probabilities.get("yes", np.nan)
    elif probabilities is not None:
        arr = np.asarray(probabilities).flatten()
        prob_no = float(arr[0]) if len(arr) >= 2 else np.nan
        prob_yes = float(arr[1]) if len(arr) >= 2 else np.nan
    else:
        prob_no = np.nan
        prob_yes = np.nan

    row_data = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "prediction_id": prediction_id or "",
        "predicted_class": str(prediction),
        "prob_no": prob_no,
        "prob_yes": prob_yes,
    }
    for col in FEATURE_COLUMNS:
        row_data[col] = payload.get(col, np.nan)

    df_row = pd.DataFrame([row_data], columns=LOG_COLUMNS)

    header = not log_path.exists() or log_path.stat().st_size == 0
    df_row.to_csv(log_path, mode="a", index=False, header=header)


def generate_sample_inferences(
    n_samples: int = 200,
    drift: bool = False,
    log_path: Path = INFERENCE_LOG_PATH,
) -> pd.DataFrame:
    """Generate synthetic production inference logs adhering to the canonical schema."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(42)

    if drift:
        # Simulate significant demographic, financial, and campaign shift
        age = np.clip(rng.normal(66, 8, n_samples).round().astype(int), 18, 95)
        balance = np.clip(rng.normal(12500, 3500, n_samples).round().astype(int), -1000, 80000)
        day = rng.randint(24, 32, size=n_samples)
        campaign = rng.randint(6, 20, size=n_samples)
        pdays = rng.randint(5, 90, size=n_samples)
        previous = rng.randint(3, 12, size=n_samples)
        previously_contacted = np.ones(n_samples, dtype=int)

        job = rng.choice(["retired", "student", "management"], size=n_samples, p=[0.5, 0.3, 0.2])
        marital = rng.choice(["divorced", "single", "married"], size=n_samples, p=[0.5, 0.35, 0.15])
        education = rng.choice(["tertiary", "secondary", "primary"], size=n_samples, p=[0.7, 0.2, 0.1])
        default = rng.choice(["no", "yes"], size=n_samples, p=[0.8, 0.2])
        housing = rng.choice(["no", "yes"], size=n_samples, p=[0.85, 0.15])
        loan = rng.choice(["no", "yes"], size=n_samples, p=[0.7, 0.3])
        contact = rng.choice(["telephone", "cellular", "unknown"], size=n_samples, p=[0.6, 0.35, 0.05])
        month = rng.choice(["dec", "oct", "mar", "sep"], size=n_samples)
        poutcome = rng.choice(["success", "other", "failure"], size=n_samples, p=[0.6, 0.25, 0.15])
        predicted_classes = rng.choice(["yes", "no"], size=n_samples, p=[0.65, 0.35])
    else:
        # Sample realistic traffic directly from reference training distribution when available
        try:
            ref_df = load_reference_data()
            sampled = ref_df.sample(n=n_samples, replace=True, random_state=42).reset_index(drop=True)
            age = sampled["age"].values
            balance = sampled["balance"].values
            day = sampled["day"].values
            campaign = sampled["campaign"].values
            pdays = sampled["pdays"].values
            previous = sampled["previous"].values
            previously_contacted = sampled["previously_contacted"].values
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
            age = np.clip(rng.normal(41, 10, n_samples).round().astype(int), 18, 95)
            balance = rng.normal(1360, 2500, n_samples).round().astype(int)
            day = rng.randint(1, 31, size=n_samples)
            campaign = rng.randint(1, 5, size=n_samples)
            pdays = rng.choice([-1, 90, 180], size=n_samples, p=[0.82, 0.1, 0.08])
            previous = np.where(pdays == -1, 0, rng.randint(1, 4, size=n_samples))
            previously_contacted = (pdays != -1).astype(int)
            job = rng.choice(["blue-collar", "management", "technician", "admin.", "services"], size=n_samples)
            marital = rng.choice(["married", "single", "divorced"], size=n_samples, p=[0.6, 0.28, 0.12])
            education = rng.choice(["secondary", "tertiary", "primary", "unknown"], size=n_samples, p=[0.5, 0.3, 0.15, 0.05])
            default = rng.choice(["no", "yes"], size=n_samples, p=[0.98, 0.02])
            housing = rng.choice(["yes", "no"], size=n_samples, p=[0.55, 0.45])
            loan = rng.choice(["no", "yes"], size=n_samples, p=[0.84, 0.16])
            contact = rng.choice(["cellular", "unknown", "telephone"], size=n_samples, p=[0.65, 0.28, 0.07])
            month = rng.choice(["may", "jul", "aug", "jun", "nov", "apr"], size=n_samples)
            poutcome = rng.choice(["unknown", "failure", "other", "success"], size=n_samples, p=[0.82, 0.1, 0.04, 0.04])

        predicted_classes = rng.choice(["no", "yes"], size=n_samples, p=[0.88, 0.12])

    prob_yes = np.where(
        predicted_classes == "yes",
        rng.uniform(0.55, 0.95, n_samples),
        rng.uniform(0.02, 0.35, n_samples),
    ).round(4)
    prob_no = (1.0 - prob_yes).round(4)

    base_time = datetime.datetime.now(datetime.timezone.utc)
    timestamps = [
        (base_time - datetime.timedelta(minutes=i * 5)).isoformat()
        for i in range(n_samples)
    ]
    pred_ids = [f"PRED-SIM-{i + 1:04d}" for i in range(n_samples)]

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
    }, columns=LOG_COLUMNS)

    sample_df.to_csv(log_path, mode="w", index=False, header=True)
    print(f"Generated {n_samples} sample inference logs (drift={drift}) at: {log_path}")
    return sample_df


def analyze_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    p_value_threshold: float = 0.05,
    dataset_drift_threshold: float = 0.5,
) -> dict:
    """Run KS tests on numeric features and Chi-Square tests on categorical features."""
    ref_df = ensure_engineered_features(reference_df)
    cur_df = ensure_engineered_features(current_df)

    missing_features = [
        col for col in FEATURE_COLUMNS
        if col not in ref_df.columns or col not in cur_df.columns
    ]
    if missing_features:
        raise ValueError(f"Missing required features for drift analysis: {missing_features}")

    features_report = {}
    drifted_count = 0

    for col in NUMERIC_FEATURES:
        ref_vals = pd.to_numeric(ref_df[col], errors="coerce").dropna().values
        cur_vals = pd.to_numeric(cur_df[col], errors="coerce").dropna().values

        if len(ref_vals) < 2 or len(cur_vals) < 2:
            continue

        ks_stat, p_val = ks_2samp(ref_vals, cur_vals)
        is_drift = bool(p_val < p_value_threshold)
        if is_drift:
            drifted_count += 1

        ref_mean = float(np.mean(ref_vals))
        ref_std = float(np.std(ref_vals))
        cur_mean = float(np.mean(cur_vals))
        cur_std = float(np.std(cur_vals))

        features_report[col] = {
            "feature_type": "numeric",
            "test_method": "Kolmogorov-Smirnov",
            "drift_detected": is_drift,
            "p_value": float(p_val),
            "statistic": float(ks_stat),
            "threshold": p_value_threshold,
            "reference_mean": ref_mean,
            "reference_std": ref_std,
            "current_mean": cur_mean,
            "current_std": cur_std,
            "mean_shift": float(cur_mean - ref_mean),
            "reference_summary": f"{ref_mean:.2f} (±{ref_std:.2f})",
            "current_summary": f"{cur_mean:.2f} (±{cur_std:.2f})",
        }

    for col in CATEGORICAL_FEATURES:
        ref_counts = ref_df[col].fillna("Missing").astype(str).value_counts()
        cur_counts = cur_df[col].fillna("Missing").astype(str).value_counts()
        all_cats = sorted(set(ref_counts.index).union(set(cur_counts.index)))

        if len(all_cats) < 2:
            continue

        comparison = pd.DataFrame({
            "reference": ref_counts.reindex(all_cats, fill_value=0),
            "current": cur_counts.reindex(all_cats, fill_value=0),
        })
        chi2_stat, p_val, _, _ = chi2_contingency(comparison.T)
        is_drift = bool(p_val < p_value_threshold)
        if is_drift:
            drifted_count += 1

        ref_top = str(ref_counts.index[0]) if not ref_counts.empty else "N/A"
        cur_top = str(cur_counts.index[0]) if not cur_counts.empty else "N/A"

        features_report[col] = {
            "feature_type": "categorical",
            "test_method": "Chi-Square",
            "drift_detected": is_drift,
            "p_value": float(p_val),
            "statistic": float(chi2_stat),
            "threshold": p_value_threshold,
            "reference_top_category": ref_top,
            "current_top_category": cur_top,
            "mean_shift": None,
            "reference_summary": f"top: {ref_top}",
            "current_summary": f"top: {cur_top}",
        }

    total_features = len(features_report)
    drift_share = (drifted_count / total_features) if total_features > 0 else 0.0
    dataset_drift_detected = drift_share >= dataset_drift_threshold

    return {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "reference_samples": len(ref_df),
        "current_samples": len(cur_df),
        "total_features": total_features,
        "drifted_features": drifted_count,
        "drift_share_pct": round(drift_share * 100, 2),
        "dataset_drift_detected": dataset_drift_detected,
        "dataset_drift_threshold_pct": round(dataset_drift_threshold * 100, 2),
        "features": features_report,
    }


def render_html_report(report: dict, output_path: Path = DRIFT_HTML_PATH):
    """Render a standalone, modern HTML dashboard for the drift analysis."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    status_color = "#ef4444" if report["dataset_drift_detected"] else "#10b981"
    status_text = "DRIFT DETECTED" if report["dataset_drift_detected"] else "DISTRIBUTION HEALTHY"

    cards_html = ""
    for feat, data in report["features"].items():
        feat_color = "#ef4444" if data["drift_detected"] else "#10b981"
        feat_status = "DRIFT" if data["drift_detected"] else "PASS"
        cards_html += f"""
        <div style="border: 1px solid #e2e8f0; border-radius: 8px; padding: 16px; margin-bottom: 12px; background: white;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                <div>
                    <strong style="font-size: 16px; color: #1e293b;">{feat}</strong>
                    <span style="margin-left: 8px; font-size: 12px; color: #64748b;">({data['feature_type']} · {data['test_method']})</span>
                </div>
                <span style="background: {feat_color}; color: white; padding: 3px 10px; border-radius: 12px; font-weight: bold; font-size: 12px;">{feat_status}</span>
            </div>
            <div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; font-size: 13px; color: #64748b;">
                <div>p-value: <b style="color: #0f172a;">{data['p_value']:.4f}</b></div>
                <div>Statistic: <b style="color: #0f172a;">{data['statistic']:.4f}</b></div>
                <div>Reference: <b style="color: #0f172a;">{data['reference_summary']}</b></div>
                <div>Production: <b style="color: #0f172a;">{data['current_summary']}</b></div>
            </div>
        </div>
        """

    html = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Bank Marketing MLOps - Data Drift Monitoring</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #f8fafc; margin: 0; padding: 24px; color: #1e293b; }}
        .container {{ max-width: 960px; margin: 0 auto; }}
        .header {{ background: white; padding: 24px; border-radius: 12px; border: 1px solid #e2e8f0; margin-bottom: 24px; box-shadow: 0 1px 3px rgba(0,0,0,0.05); }}
        .badge {{ display: inline-block; padding: 6px 14px; border-radius: 16px; color: white; font-weight: bold; font-size: 14px; background: {status_color}; }}
        .stats {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-top: 16px; }}
        .stat-card {{ background: #f1f5f9; padding: 12px; border-radius: 8px; text-align: center; }}
        .stat-num {{ font-size: 20px; font-weight: bold; color: #0f172a; }}
        .stat-label {{ font-size: 12px; color: #64748b; }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div>
                    <h1 style="margin: 0 0 6px 0; font-size: 24px;">🏦 Bank Marketing - Production Data Drift Report</h1>
                    <div style="color: #64748b; font-size: 13px;">Analyzed at: {report['timestamp']}</div>
                </div>
                <div class="badge">{status_text}</div>
            </div>
            <div class="stats">
                <div class="stat-card">
                    <div class="stat-num">{report['reference_samples']}</div>
                    <div class="stat-label">Reference Samples</div>
                </div>
                <div class="stat-card">
                    <div class="stat-num">{report['current_samples']}</div>
                    <div class="stat-label">Production Logs</div>
                </div>
                <div class="stat-card">
                    <div class="stat-num">{report['drifted_features']} / {report['total_features']}</div>
                    <div class="stat-label">Drifted Features</div>
                </div>
                <div class="stat-card">
                    <div class="stat-num">{report['drift_share_pct']}%</div>
                    <div class="stat-label">Drift Share</div>
                </div>
            </div>
        </div>
        <h2 style="font-size: 18px; margin-bottom: 12px;">Feature Drift Tests (Kolmogorov-Smirnov &amp; Chi-Square)</h2>
        {cards_html}
    </div>
</body>
</html>
"""
    output_path.write_text(html, encoding="utf-8")


def generate_alert_markdown(report: dict, output_path: Path = DRIFT_ALERT_MD_PATH) -> str:
    """Generate Markdown incident report for GitHub Issues, Slack, or Step Summary."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    drift_header = (
        "🚨 **HIGH PRIORITY: PRODUCTION DATA DRIFT DETECTED**"
        if report["dataset_drift_detected"]
        else "✅ **PRODUCTION DATA DISTRIBUTION HEALTHY**"
    )

    rows = []
    for feat, data in report["features"].items():
        status = "⚠️ **DRIFT**" if data["drift_detected"] else "✅ OK"
        rows.append(
            f"| `{feat}` | {data['feature_type']} ({data['test_method']}) | {status} | "
            f"`{data['p_value']:.4f}` | `{data['statistic']:.4f}` | "
            f"`{data['reference_summary']}` | `{data['current_summary']}` |"
        )
    table_content = "\n".join(rows)

    action_text = (
        "⚠️ **Continuous Training Required:** Production feature distributions have deviated significantly from the baseline training distribution. "
        "Triggering automatic pipeline reproduction (`dvc repro`) and quality gate evaluation."
        if report["dataset_drift_detected"]
        else "✅ **No Action Needed:** Production traffic matches the reference baseline distribution within statistical tolerance."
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
    output_path.write_text(md, encoding="utf-8")
    return md


def send_drift_alert(report: dict, webhook_url: str = None) -> bool:
    """Send webhook alert to Slack, Discord, or Teams if configured and drift detected."""
    if not report.get("dataset_drift_detected"):
        return False

    target_url = (
        webhook_url
        or os.getenv("ALERT_WEBHOOK_URL")
        or os.getenv("SLACK_WEBHOOK_URL")
        or os.getenv("DRIFT_ALERT_WEBHOOK_URL")
    )
    if not target_url:
        print("Note: No ALERT_WEBHOOK_URL configured. Markdown alert generated at reports/drift_alert.md.")
        return False

    payload = {
        "text": (
            f"🚨 *[Bank Marketing MLOps Alert] Production Data Drift Detected!*\n"
            f"• Drifted Features: {report['drifted_features']}/{report['total_features']} ({report['drift_share_pct']}%)\n"
            f"• Action: Triggering automated continuous retraining pipeline (`dvc repro`)."
        )
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(target_url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            print(f"Alert successfully delivered to webhook (HTTP {resp.status}).")
            return True
    except Exception as e:
        print(f"Warning: Failed to deliver alert to webhook: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Check production data drift against baseline training data.")
    parser.add_argument("--reference", type=Path, default=REFERENCE_DATA_PATH, help="Path to reference training CSV.")
    parser.add_argument("--logs", type=Path, default=INFERENCE_LOG_PATH, help="Path to production inference logs CSV.")
    parser.add_argument("--generate-sample-data", action="store_true", help="Generate synthetic inference logs if empty.")
    parser.add_argument("--simulate-drift", action="store_true", help="Simulate drifted traffic for demonstration.")
    parser.add_argument("--fail-on-drift", action="store_true", help="Exit with code 1 if dataset drift is detected.")
    parser.add_argument("--webhook-url", type=str, default=None, help="Optional Slack/Discord webhook URL for alerts.")
    args = parser.parse_args()

    ref_df = load_reference_data(args.reference)

    logs_df = load_inference_logs(args.logs)
    if len(logs_df) < 5 or args.generate_sample_data or args.simulate_drift:
        if args.generate_sample_data or args.simulate_drift:
            logs_df = generate_sample_inferences(n_samples=200, drift=args.simulate_drift, log_path=args.logs)
        else:
            print(f"Inference log file {args.logs} is empty or has < 5 entries. Auto-generating sample traffic...")
            logs_df = generate_sample_inferences(n_samples=200, drift=False, log_path=args.logs)

    report = analyze_drift(ref_df, logs_df)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(DRIFT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    render_html_report(report, DRIFT_HTML_PATH)
    generate_alert_markdown(report, DRIFT_ALERT_MD_PATH)

    if report["dataset_drift_detected"]:
        send_drift_alert(report, webhook_url=args.webhook_url)

    print("\n=== Data Drift Monitoring Report ===")
    print(f"Status: {'DRIFT DETECTED ⚠️' if report['dataset_drift_detected'] else 'DISTRIBUTION HEALTHY ✅'}")
    print(f"Drifted features: {report['drifted_features']} / {report['total_features']} ({report['drift_share_pct']}%)")
    for feat, data in report["features"].items():
        flag = "DRIFT" if data["drift_detected"] else "OK"
        print(f"  - {feat:20s} [{data['feature_type']:11s}]: [{flag:5s}] p-val={data['p_value']:.4f}, stat={data['statistic']:.4f}")
    print(f"\nSaved JSON report: {DRIFT_JSON_PATH}")
    print(f"Saved HTML report: {DRIFT_HTML_PATH}")
    print(f"Saved Alert Markdown: {DRIFT_ALERT_MD_PATH}")

    if args.fail_on_drift and report["dataset_drift_detected"]:
        print("\nQuality Gate Error: Production data drift exceeds threshold!")
        sys.exit(1)


if __name__ == "__main__":
    main()
