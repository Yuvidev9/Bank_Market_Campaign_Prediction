
"""
Streamlit serving application for the Bank Marketing MLOps Pipeline.

Features:
- Live model inference with subscription probability visualization.
- Production payload and prediction logging for data drift tracking.
- Interactive model metadata, multi-criteria benchmark, and lineage inspector.
- Real-time data drift monitoring dashboard (KS & Chi-Square tests).
- Training, validation and test accuracy comparison for all nine models.
"""

from pathlib import Path
import json
import time
import uuid

import joblib
import pandas as pd
import streamlit as st

from src.monitor_drift import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    INFERENCE_LOG_PATH,
    NUMERIC_FEATURES,
    REFERENCE_DATA_PATH,
    analyze_drift,
    load_inference_logs,
    load_reference_data,
    log_inference,
    render_html_report,
    generate_alert_markdown,
    DRIFT_JSON_PATH,
    DRIFT_HTML_PATH,
    DRIFT_ALERT_MD_PATH,
)


# -----------------------------------------------------------------------------
# PROJECT PATHS
# -----------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent

# Streamlit deployment artifacts
ARTIFACTS_DIR = PROJECT_ROOT / "streamlit_artifacts"

MODEL_PATH = ARTIFACTS_DIR / "model.pkl"

SELECTION_PATH = ARTIFACTS_DIR / "model_selection.json"

METRICS_PATH = ARTIFACTS_DIR / "metrics.json"

DETAILS_PATH = ARTIFACTS_DIR / "evaluation_details.json"

COMPARISON_CSV_PATH = ARTIFACTS_DIR / "model_comparison.csv"


# -----------------------------------------------------------------------------
# STREAMLIT CONFIGURATION
# -----------------------------------------------------------------------------

st.set_page_config(
    page_title="Bank Marketing MLOps Production Portal",
    page_icon="🏦",
    layout="wide",
)


# -----------------------------------------------------------------------------
# LOAD CHAMPION MODEL
# -----------------------------------------------------------------------------

@st.cache_resource
def load_champion_model():

    if not MODEL_PATH.exists():

        # Cloud deployment fallback:
        # Automatically train a Logistic Regression model
        # if the champion model artifact is unavailable.

        raw_path = (
            PROJECT_ROOT / "data" / "raw" / "bank_marketing.csv"
        )

        if raw_path.exists():

            from sklearn.compose import ColumnTransformer
            from sklearn.impute import SimpleImputer
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import Pipeline
            from sklearn.preprocessing import OneHotEncoder, StandardScaler

            raw_data = (
                pd.read_csv(raw_path, sep=";")
                .drop(columns=["duration"])
                .drop_duplicates()
            )

            raw_data["previously_contacted"] = (
                raw_data["pdays"] != -1
            ).astype(int)

            X = raw_data[FEATURE_COLUMNS]
            y = raw_data["y"]

            pre = ColumnTransformer(
                transformers=[
                    (
                        "num",
                        Pipeline([
                            (
                                "imputer",
                                SimpleImputer(strategy="median")
                            ),
                            (
                                "scaler",
                                StandardScaler()
                            ),
                        ]),
                        NUMERIC_FEATURES,
                    ),
                    (
                        "cat",
                        Pipeline([
                            (
                                "imputer",
                                SimpleImputer(strategy="most_frequent")
                            ),
                            (
                                "encoder",
                                OneHotEncoder(
                                    handle_unknown="ignore",
                                    sparse_output=False,
                                ),
                            ),
                        ]),
                        CATEGORICAL_FEATURES,
                    ),
                ],
                verbose_feature_names_out=False,
            )

            fallback_pipeline = Pipeline([
                ("Preprocessor", pre),
                (
                    "Model",
                    LogisticRegression(
                        max_iter=1000,
                        random_state=42,
                    ),
                ),
            ])

            fallback_pipeline.fit(X, y)

            MODEL_PATH.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            joblib.dump(
                fallback_pipeline,
                MODEL_PATH,
            )

            return fallback_pipeline

        return None

    return joblib.load(MODEL_PATH)


# -----------------------------------------------------------------------------
# LOAD MODEL REPORTS
# -----------------------------------------------------------------------------

@st.cache_data
def load_reports():

    selection = None
    metrics = None
    details = None

    # Load model selection information.

    if SELECTION_PATH.exists():

        with open(
            SELECTION_PATH,
            "r",
            encoding="utf-8",
        ) as f:

            selection = json.load(f)

    # Load champion test metrics.

    if METRICS_PATH.exists():

        with open(
            METRICS_PATH,
            "r",
            encoding="utf-8",
        ) as f:

            metrics = json.load(f)

    # Load detailed evaluation results for all nine models.

    if DETAILS_PATH.exists():

        with open(
            DETAILS_PATH,
            "r",
            encoding="utf-8",
        ) as f:

            details = json.load(f)

    return selection, metrics, details


# -----------------------------------------------------------------------------
# HELPER FUNCTIONS
# -----------------------------------------------------------------------------

def pretty_label(label: str) -> str:

    val = str(label).strip().lower()

    if val in {"1", "yes", "true"}:
        return "Yes (Subscribe)"

    if val in {"0", "no", "false"}:
        return "No (Decline)"

    return str(label)


# -----------------------------------------------------------------------------
# MODEL NAME MAPPING
# -----------------------------------------------------------------------------

MODEL_NAME_MAPPING = {

    "Logistic Regression": "LogisticRegression",

    "Decision Tree": "DecisionTree",

    "SVM (Linear)": "SVM",

    "Gaussian NB": "GaussianNB",

    "Random Forest": "RandomForest",

    "Gradient Boosting": "GradientBoosting",

    "Logistic Regression + SMOTENC": "LogisticRegression_SMOTE",

    "Random Forest + SMOTENC": "RandomForest_SMOTE",

    "Optimized Random Forest": "OptimizedRandomForest",
}


# -----------------------------------------------------------------------------
# LOAD APPLICATION COMPONENTS
# -----------------------------------------------------------------------------

model = load_champion_model()

selection, metrics, details = load_reports()


# -----------------------------------------------------------------------------
# SIDEBAR: MODEL LINEAGE & SYSTEM INFORMATION
# -----------------------------------------------------------------------------

with st.sidebar:

    st.title("🏦 MLOps Platform")

    st.caption("Automated Champion Model Serving")

    if selection and "champion" in selection:

        champ = selection["champion"]

        crit = champ.get("criteria", {})

        st.subheader("🏆 Active Champion")

        st.info(
            f"**Model:** "
            f"{champ.get('display_name', champ.get('model_name'))}"
        )

        col_a, col_b = st.columns(2)

        with col_a:

            st.metric(
                "Val Acc",
                f"{crit.get('validation_accuracy_pct', 0.0):.1f}%",
            )

            st.metric(
                "Latency",
                f"{crit.get('prediction_time_ms', 0.0):.2f} ms",
            )

        with col_b:

            if metrics:

                st.metric(
                    "Test Acc",
                    f"{metrics.get('accuracy', 0.0) * 100:.1f}%",
                )

            st.metric(
                "Size",
                f"{crit.get('model_size_mb', 0.0):.3f} MB",
            )

        if metrics and "roc_auc" in metrics:

            st.metric(
                "Test ROC-AUC",
                f"{metrics['roc_auc'] * 100:.1f}%",
            )

        with st.expander("Selection Rationale"):

            st.write(
                champ.get(
                    "explanation",
                    "Selected via multi-criteria rules.",
                )
            )

    else:

        st.warning(
            "Model metadata not found. Run `dvc repro` to build."
        )

    st.divider()

    st.subheader("📡 Live Monitoring")

    log_df = load_inference_logs(INFERENCE_LOG_PATH)

    st.metric(
        "Logged Inferences",
        len(log_df),
    )

    st.caption(
        "Powered by DVC, MLflow, Optuna & Streamlit"
    )


# -----------------------------------------------------------------------------
# MAIN APPLICATION TABS
# -----------------------------------------------------------------------------

tab_predict, tab_metrics, tab_monitoring = st.tabs([
    "🏦 Live Inference",
    "📊 Model Lineage & Metrics",
    "🛡️ Data Drift & Monitoring",
])


# =============================================================================
# TAB 1: LIVE PREDICTION
# =============================================================================

with tab_predict:

    st.header(
        "Customer Term Deposit Subscription Prediction"
    )

    st.write(
        "Provide the customer and campaign details below "
        "to receive real-time predictions from the production champion model:"
    )

    if model is None:

        st.error(
            f"Champion model not found at `{MODEL_PATH}`. "
            "Please run `dvc repro` to train and select the champion model."
        )

        st.stop()

    with st.form("prediction_form"):

        col1, col2, col3 = st.columns(3)

        with col1:

            age = st.number_input(
                "Age",
                min_value=18,
                max_value=100,
                value=35,
            )

            job = st.selectbox(
                "Job",
                [
                    "admin.",
                    "blue-collar",
                    "entrepreneur",
                    "housemaid",
                    "management",
                    "retired",
                    "self-employed",
                    "services",
                    "student",
                    "technician",
                    "unemployed",
                    "unknown",
                ],
            )

            marital = st.selectbox(
                "Marital Status",
                ["married", "single", "divorced"],
            )

            education = st.selectbox(
                "Education",
                ["primary", "secondary", "tertiary", "unknown"],
            )

            default = st.selectbox(
                "Credit in Default",
                ["no", "yes"],
            )

            balance = st.number_input(
                "Average Yearly Balance (EUR)",
                value=1000,
            )

        with col2:

            housing = st.selectbox(
                "Housing Loan",
                ["no", "yes"],
            )

            loan = st.selectbox(
                "Personal Loan",
                ["no", "yes"],
            )

            contact = st.selectbox(
                "Contact Communication Type",
                ["cellular", "telephone", "unknown"],
            )

            day = st.number_input(
                "Last Contact Day of Month",
                min_value=1,
                max_value=31,
                value=15,
            )

            month = st.selectbox(
                "Last Contact Month",
                [
                    "jan", "feb", "mar", "apr",
                    "may", "jun", "jul", "aug",
                    "sep", "oct", "nov", "dec",
                ],
            )

        with col3:

            campaign = st.number_input(
                "Contacts During Campaign",
                min_value=1,
                value=1,
            )

            pdays = st.number_input(
                "Days Since Previous Contact (-1 = never)",
                min_value=-1,
                value=-1,
            )

            previous = st.number_input(
                "Previous Campaign Contacts",
                min_value=0,
                value=0,
            )

            poutcome = st.selectbox(
                "Previous Campaign Outcome",
                ["unknown", "success", "failure", "other"],
            )

        submitted = st.form_submit_button(
            "Predict Subscription",
            type="primary",
            use_container_width=True,
        )

    # -------------------------------------------------------------------------
    # GENERATE PREDICTION
    # -------------------------------------------------------------------------

    if submitted:

        previously_contacted = int(pdays != -1)

        input_data = pd.DataFrame(
            [{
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
            }],
            columns=FEATURE_COLUMNS,
        )

        prediction_id = (
            f"PRED-{uuid.uuid4().hex[:12].upper()}"
        )

        start_time = time.perf_counter()

        prediction = model.predict(input_data)[0]

        latency_ms = (
            time.perf_counter() - start_time
        ) * 1000.0

        proba_dict = None

        if hasattr(model, "predict_proba"):

            proba = model.predict_proba(input_data)[0]

            classes = [
                str(c).lower()
                for c in model.classes_
            ]

            proba_dict = {
                classes[i]: float(proba[i])
                for i in range(len(classes))
            }

        # Log prediction for production monitoring.

        log_inference(
            input_data,
            str(prediction),
            proba_dict,
            prediction_id=prediction_id,
        )

        pred_clean = str(prediction).strip().lower()

        if pred_clean == "yes":

            st.success(
                f"### Predicted Outcome: **{pretty_label(prediction)}**"
            )

        else:

            st.warning(
                f"### Predicted Outcome: **{pretty_label(prediction)}**"
            )

        m1, m2, m3 = st.columns(3)

        m1.metric(
            "Prediction ID",
            prediction_id,
        )

        if proba_dict:

            m2.metric(
                "Subscription Probability",
                f"{proba_dict.get('yes', 0.0) * 100:.2f}%",
            )

        m3.metric(
            "Inference Latency",
            f"{latency_ms:.2f} ms",
        )

        if proba_dict:

            st.write("##### Prediction Probabilities")

            proba_df = pd.DataFrame(
                [
                    {
                        "Outcome": "No Subscription",
                        "Probability": proba_dict.get("no", 0.0),
                    },
                    {
                        "Outcome": "Subscription (Yes)",
                        "Probability": proba_dict.get("yes", 0.0),
                    },
                ]
            ).set_index("Outcome")

            st.bar_chart(proba_df)


# =============================================================================
# TAB 2: MODEL LINEAGE & METRICS
# =============================================================================

with tab_metrics:

    st.header(
        "Model Lineage & Multi-Criteria Benchmark"
    )

    # -------------------------------------------------------------------------
    # COMPLETE NINE-MODEL COMPARISON
    # -------------------------------------------------------------------------

    if (
        COMPARISON_CSV_PATH.exists()
        and selection
        and details
    ):

        comp_df = pd.read_csv(
            COMPARISON_CSV_PATH
        )

        all_test_metrics = details.get(
            "all_models_test_metrics",
            {}
        )

        training_accuracy = []
        validation_accuracy = []
        test_accuracy = []

        # Build training, validation and test accuracy columns.
        # Model selection JSON contains training and validation accuracy.
        # Evaluation details JSON contains test accuracy.

        for _, row in comp_df.iterrows():

            display_name = row["Model"]

            model_key = MODEL_NAME_MAPPING.get(
                display_name
            )

            if model_key and model_key in selection:

                model_info = selection[model_key]

                train_acc = (
                    model_info["training_accuracy"] * 100
                )

                val_acc = (
                    model_info["validation_accuracy"] * 100
                )

                test_info = all_test_metrics.get(
                    model_key,
                    {}
                )

                test_acc = (
                    test_info.get(
                        "accuracy",
                        float("nan")
                    ) * 100
                )

            else:

                train_acc = float("nan")

                val_acc = float("nan")

                test_acc = float("nan")

            training_accuracy.append(train_acc)

            validation_accuracy.append(val_acc)

            test_accuracy.append(test_acc)

        # Add the three accuracy columns after the Model column.

        comp_df.insert(
            1,
            "Training Accuracy %",
            training_accuracy
        )

        comp_df.insert(
            2,
            "Validation Accuracy %",
            validation_accuracy
        )

        comp_df.insert(
            3,
            "Test Accuracy %",
            test_accuracy
        )

        # Remove the old single Accuracy column.

        if "Accuracy %" in comp_df.columns:

            comp_df.drop(
                columns=["Accuracy %"],
                inplace=True
            )

        # Round the three accuracy columns.

        accuracy_columns = [
            "Training Accuracy %",
            "Validation Accuracy %",
            "Test Accuracy %",
        ]

        comp_df[accuracy_columns] = comp_df[
            accuracy_columns
        ].round(2)

        st.write(
            f"All **{len(comp_df)} candidate models** were evaluated "
            "across multiple criteria to select the production champion:"
        )

        st.dataframe(
            comp_df,
            use_container_width=True,
            hide_index=True,
        )

        # Explain the accuracy columns.

        with st.expander("Understand the accuracy columns"):

            st.markdown(
                """
                - **Training Accuracy:** Mean accuracy on the training
                  portions of cross-validation folds.
                - **Validation Accuracy:** Mean accuracy on the validation
                  portions of cross-validation folds.
                - **Test Accuracy:** Accuracy on the untouched final
                  test dataset.

                Test accuracy is used only for final evaluation and comparison.
                It is not used to select the production champion.
                """
            )

    elif selection:

        st.warning(
            "Comparison CSV or evaluation details are missing. "
            "Run `dvc repro model_evaluation` to generate the reports."
        )

    else:

        st.info(
            "Run `dvc repro` to generate comparison metrics."
        )

    # -------------------------------------------------------------------------
    # CHAMPION TEST SET EVALUATION
    # -------------------------------------------------------------------------

    if metrics:

        st.subheader(
            "Quarantined Test Set Evaluation (Champion)"
        )

        c1, c2, c3, c4, c5 = st.columns(5)

        c1.metric(
            "Test Accuracy",
            f"{metrics.get('accuracy', 0.0) * 100:.2f}%",
        )

        c2.metric(
            "ROC-AUC",
            f"{metrics.get('roc_auc', 0.0) * 100:.2f}%",
        )

        c3.metric(
            "F1 Macro",
            f"{metrics.get('f1_macro', 0.0) * 100:.2f}%",
        )

        c4.metric(
            "Precision Macro",
            f"{metrics.get('precision_macro', 0.0) * 100:.2f}%",
        )

        c5.metric(
            "Recall Macro",
            f"{metrics.get('recall_macro', 0.0) * 100:.2f}%",
        )

        # Positive class metrics.

        st.subheader(
            "Champion Positive-Class Performance"
        )

        p1, p2, p3 = st.columns(3)

        p1.metric(
            "Test Precision (Yes)",
            f"{metrics.get('precision_yes', 0.0) * 100:.2f}%",
        )

        p2.metric(
            "Test Recall (Yes)",
            f"{metrics.get('recall_yes', 0.0) * 100:.2f}%",
        )

        p3.metric(
            "Test F1 (Yes)",
            f"{metrics.get('f1_yes', 0.0) * 100:.2f}%",
        )


# =============================================================================
# TAB 3: DATA DRIFT & MONITORING
# =============================================================================

with tab_monitoring:

    st.header("Production Data Drift & Quality Monitoring")

    st.write(
        "Monitoring production inputs against the reference training dataset using "
        "**Kolmogorov-Smirnov (KS)** tests for numeric features and "
        "**Chi-Square** tests for categorical features."
    )

    # Read the latest production inference log on every Streamlit rerun.
    log_df = load_inference_logs(INFERENCE_LOG_PATH)

    reference_exists = (
        REFERENCE_DATA_PATH.exists()
        or (PROJECT_ROOT / "data" / "raw" / "bank_marketing.csv").exists()
    )

    info_col1, info_col2 = st.columns(2)

    info_col1.metric(
        "Production Inferences",
        len(log_df),
    )

    info_col2.metric(
        "Reference Dataset",
        "Available" if reference_exists else "Missing",
    )

    st.caption(
        f"Inference log: `{INFERENCE_LOG_PATH}`"
    )

    if not reference_exists:

        st.error(
            "Reference dataset was not found. Make sure `data/processed/train.csv` "
            "or `data/raw/bank_marketing.csv` is included in the deployed repository."
        )

    # IMPORTANT:
    # This button is always displayed.
    # It is not placed inside an if-not-empty condition.

    run_check = st.button(
        "Run Drift Check",
        type="primary",
        use_container_width=False,
        key="run_drift_check_button",
    )

    if run_check:

        if log_df.empty:

            st.warning(
                "No production inference records are available yet. "
                "Go to the Live Inference tab and submit predictions first."
            )

        elif len(log_df) < 2:

            st.warning(
                f"Only {len(log_df)} production record is available. "
                "At least 2 real inference records are required for statistical drift tests."
            )

        elif not reference_exists:

            st.error(
                "Cannot run drift analysis because the reference dataset is missing."
            )

        else:

            try:

                with st.spinner(
                    "Comparing production data with the reference dataset..."
                ):

                    # Load reference data.

                    ref_df = load_reference_data(
                        REFERENCE_DATA_PATH
                    )

                    # Perform drift analysis.

                    report = analyze_drift(
                        ref_df,
                        log_df,
                    )

                    # Create the reports directory if necessary.

                    DRIFT_JSON_PATH.parent.mkdir(
                        parents=True,
                        exist_ok=True,
                    )

                    # Save JSON report.

                    with open(
                        DRIFT_JSON_PATH,
                        "w",
                        encoding="utf-8",
                    ) as report_file:

                        json.dump(
                            report,
                            report_file,
                            indent=4,
                        )

                    # Save HTML report.

                    render_html_report(
                        report,
                        DRIFT_HTML_PATH,
                    )

                    # Generate Markdown alert report.

                    alert_markdown = generate_alert_markdown(
                        report,
                        DRIFT_ALERT_MD_PATH,
                    )

                    # Store the latest report in Streamlit session state.

                    st.session_state["latest_drift_report"] = report

                    st.session_state["latest_drift_markdown"] = (
                        alert_markdown
                    )

                st.success(
                    "Drift check completed successfully. Reports generated."
                )

            except Exception as error:

                st.error(
                    "Drift check failed. See the error details below."
                )

                st.exception(error)

    # -------------------------------------------------------------------------
    # DISPLAY LATEST DRIFT REPORT
    # -------------------------------------------------------------------------

    report = st.session_state.get(
        "latest_drift_report"
    )

    if report:

        st.divider()

        st.subheader(
            "Drift Analysis Results"
        )

        if report["dataset_drift_detected"]:

            st.error(
                "⚠️ DRIFT DETECTED"
            )

        else:

            st.success(
                "✅ HEALTHY DISTRIBUTION"
            )

        metric1, metric2, metric3 = st.columns(3)

        metric1.metric(
            "Drifted Features",
            f"{report['drifted_features']} / {report['total_features']}",
        )

        metric2.metric(
            "Drift Share",
            f"{report['drift_share_pct']}%",
        )

        metric3.metric(
            "Production Samples",
            report["current_samples"],
        )

        st.caption(
            f"Report timestamp: {report['timestamp']}"
        )

        # Build feature-level drift results table.

        drift_rows = []

        for feature_name, feature_data in report["features"].items():

            drift_rows.append({

                "Feature": feature_name,

                "Type": feature_data["feature_type"],

                "Test": feature_data["test_method"],

                "Status": (
                    "DRIFT ⚠️"
                    if feature_data["drift_detected"]
                    else "HEALTHY ✅"
                ),

                "p-value": round(
                    feature_data["p_value"],
                    4,
                ),

                "Statistic": round(
                    feature_data["statistic"],
                    4,
                ),

                "Reference": feature_data["reference_summary"],

                "Production": feature_data["current_summary"],

            })

        st.dataframe(
            pd.DataFrame(drift_rows),
            use_container_width=True,
            hide_index=True,
        )

        # ---------------------------------------------------------------------
        # DOWNLOAD REPORTS
        # ---------------------------------------------------------------------

        download_col1, download_col2 = st.columns(2)

        if DRIFT_HTML_PATH.exists():

            with open(
                DRIFT_HTML_PATH,
                "rb",
            ) as html_file:

                download_col1.download_button(
                    "Download HTML Report",
                    data=html_file.read(),
                    file_name="drift_report.html",
                    mime="text/html",
                )

        markdown_report = st.session_state.get(
            "latest_drift_markdown",
            "",
        )

        if markdown_report:

            download_col2.download_button(
                "Download Markdown Alert",
                data=markdown_report,
                file_name="drift_alert.md",
                mime="text/markdown",
            )

    # -------------------------------------------------------------------------
    # RECENT PRODUCTION INFERENCE LOGS
    # -------------------------------------------------------------------------

    with st.expander(
        "View Recent Production Logs (Last 10 Requests)"
    ):

        if log_df.empty:

            st.info(
                "No production inference logs are available yet."
            )

        else:

            st.dataframe(
                log_df.tail(10),
                use_container_width=True,
                hide_index=True,
            )
