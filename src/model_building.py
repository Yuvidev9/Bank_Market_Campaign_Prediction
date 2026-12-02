
"""
Bank Marketing Campaign Prediction - MLOps Model Building

Nine candidate models:
1. Logistic Regression
2. Decision Tree
3. SVM
4. Gaussian NB
5. Random Forest
6. Gradient Boosting (HistGradientBoostingClassifier)
7. Logistic Regression + SMOTENC
8. Random Forest + SMOTENC
9. Optimized Random Forest (Sprint 3 parameters)

Champion selection uses balanced predictive performance and deployment
efficiency. The test set is not used in this file.
"""

from pathlib import Path
import json
import os
import shutil
import time
import warnings

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import optuna
import pandas as pd
import yaml

from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline

from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)


# ================================================================
# 1. PATHS AND FEATURES
# ================================================================

X_TRAIN_PATH = Path("data/processed/X_train.csv")
Y_TRAIN_PATH = Path("data/processed/y_train.csv")

MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")

SELECTION_PATH = REPORTS_DIR / "model_selection.json"
COMPARISON_CSV_PATH = REPORTS_DIR / "model_comparison.csv"
COMPARISON_MD_PATH = REPORTS_DIR / "model_comparison.md"

TARGET = "y"
POSITIVE_LABEL = "yes"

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


# ================================================================
# 2. NINE MODEL CANDIDATES
# ================================================================

MODEL_NAMES = [
    "LogisticRegression",
    "DecisionTree",
    "SVM",
    "GaussianNB",
    "RandomForest",
    "GradientBoosting",
    "LogisticRegression_SMOTE",
    "RandomForest_SMOTE",
    "OptimizedRandomForest",
]

DISPLAY_NAMES = {
    "LogisticRegression": "Logistic Regression",
    "DecisionTree": "Decision Tree",
    "SVM": "SVM (Linear)",
    "GaussianNB": "Gaussian NB",
    "RandomForest": "Random Forest",
    "GradientBoosting": "Gradient Boosting",
    "LogisticRegression_SMOTE": "Logistic Regression + SMOTENC",
    "RandomForest_SMOTE": "Random Forest + SMOTENC",
    "OptimizedRandomForest": "Optimized Random Forest ",
}

OPTIMIZED_RF_PARAMS = {
    "n_estimators": 100,
    "min_samples_split": 5,
    "min_samples_leaf": 2,
    "max_features": "log2",
    "max_depth": None,
    "criterion": "gini",
    "bootstrap": True,
}


def get_base_model_name(model_name):
    if model_name == "LogisticRegression_SMOTE":
        return "LogisticRegression"

    if model_name in [
        "RandomForest_SMOTE",
        "OptimizedRandomForest",
    ]:
        return "RandomForest"

    return model_name


def uses_smote(model_name):
    return model_name in [
        "LogisticRegression_SMOTE",
        "RandomForest_SMOTE",
    ]


# ================================================================
# 3. OPTUNA SEARCH SPACES
# ================================================================

def suggest_params(model_name, trial):

    base_model = get_base_model_name(model_name)

    scaler_type = trial.suggest_categorical(
        "scaler_type",
        ["standard", "minmax"],
    )

    if base_model == "LogisticRegression":

        params = {
            "C": trial.suggest_float(
                "C", 1e-3, 10.0, log=True
            ),
        }

    elif base_model == "DecisionTree":

        params = {
            "criterion": trial.suggest_categorical(
                "criterion",
                ["gini", "entropy", "log_loss"],
            ),
            "max_depth": trial.suggest_int(
                "max_depth", 2, 18
            ),
            "min_samples_split": trial.suggest_int(
                "min_samples_split", 2, 30
            ),
            "min_samples_leaf": trial.suggest_int(
                "min_samples_leaf", 2, 30
            ),
            "max_features": trial.suggest_categorical(
                "max_features",
                [None, "sqrt", "log2"],
            ),
        }

    elif base_model == "SVM":

        params = {
            "C": trial.suggest_float(
                "C", 1e-3, 10.0, log=True
            ),
        }

    elif base_model == "GaussianNB":

        params = {
            "var_smoothing": trial.suggest_float(
                "var_smoothing",
                1e-11,
                1e-5,
                log=True,
            ),
        }

    elif base_model == "RandomForest":

        params = {
            "n_estimators": trial.suggest_int(
                "n_estimators", 50, 200, step=50
            ),
            "criterion": trial.suggest_categorical(
                "criterion",
                ["gini", "entropy", "log_loss"],
            ),
            "max_depth": trial.suggest_int(
                "max_depth", 4, 16
            ),
            "min_samples_split": trial.suggest_int(
                "min_samples_split", 2, 20
            ),
            "min_samples_leaf": trial.suggest_int(
                "min_samples_leaf", 2, 20
            ),
            "max_features": trial.suggest_categorical(
                "max_features",
                ["sqrt", "log2"],
            ),
            "bootstrap": trial.suggest_categorical(
                "bootstrap", [True, False]
            ),
        }

    elif base_model == "GradientBoosting":

        params = {
            "max_iter": trial.suggest_int(
                "max_iter", 50, 250, step=50
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate",
                0.01,
                0.3,
                log=True,
            ),
            "max_depth": trial.suggest_int(
                "max_depth", 2, 8
            ),
            "min_samples_leaf": trial.suggest_int(
                "min_samples_leaf", 10, 60
            ),
            "l2_regularization": trial.suggest_float(
                "l2_regularization",
                1e-4,
                10.0,
                log=True,
            ),
        }

    else:
        raise ValueError(f"Unknown model: {model_name}")

    return scaler_type, params


# ================================================================
# 4. PREPROCESSING
# ================================================================

def build_regular_preprocessor(scaler_type):

    if scaler_type == "standard":
        scaler = StandardScaler()
    else:
        scaler = MinMaxScaler()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", scaler),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
        )),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        verbose_feature_names_out=False,
    )

    return preprocessor


def build_smote_preprocessing(scaler_type):

    if scaler_type == "standard":
        scaler = StandardScaler()
    else:
        scaler = MinMaxScaler()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", scaler),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        verbose_feature_names_out=False,
    )

    categorical_indices = list(range(
        len(NUMERIC_FEATURES),
        len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES),
    ))

    sampler = SMOTENC(
        categorical_features=categorical_indices,
        random_state=42,
        k_neighbors=5,
    )

    numeric_indices = list(range(len(NUMERIC_FEATURES)))

    postprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric_indices),
            ("cat", OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
            ), categorical_indices),
        ],
        verbose_feature_names_out=False,
    )

    return preprocessor, sampler, postprocessor


# ================================================================
# 5. MODEL PIPELINE
# ================================================================

def build_pipeline(
    model_name,
    params,
    scaler_type,
    random_state=42,
):

    base_model = get_base_model_name(model_name)

    if base_model == "LogisticRegression":

        estimator = LogisticRegression(
            **params,
            max_iter=1000,
            random_state=random_state,
        )

    elif base_model == "DecisionTree":

        estimator = DecisionTreeClassifier(
            **params,
            random_state=random_state,
        )

    elif base_model == "SVM":

        base_svc = LinearSVC(
            **params,
            dual="auto",
            max_iter=3000,
            random_state=random_state,
        )

        estimator = CalibratedClassifierCV(
            base_svc,
            cv=3,
        )

    elif base_model == "GaussianNB":

        estimator = GaussianNB(**params)

    elif base_model == "RandomForest":

        estimator = RandomForestClassifier(
            **params,
            random_state=random_state,
            n_jobs=-1,
        )

    elif base_model == "GradientBoosting":

        estimator = HistGradientBoostingClassifier(
            **params,
            random_state=random_state,
        )

    else:
        raise ValueError(f"Unknown model: {model_name}")

    if uses_smote(model_name):

        preprocessor, sampler, postprocessor = (
            build_smote_preprocessing(scaler_type)
        )

        return ImbPipeline([
            ("Preprocessor", preprocessor),
            ("SMOTENC", sampler),
            ("Postprocessor", postprocessor),
            ("Model", estimator),
        ])

    return Pipeline([
        (
            "Preprocessor",
            build_regular_preprocessor(scaler_type),
        ),
        ("Model", estimator),
    ])


# ================================================================
# 6. CROSS-VALIDATION METRICS
# ================================================================

SCORING = {
    "accuracy": "accuracy",
    "f1_yes": make_scorer(
        f1_score,
        pos_label=POSITIVE_LABEL,
        zero_division=0,
    ),
    "recall_yes": make_scorer(
        recall_score,
        pos_label=POSITIVE_LABEL,
        zero_division=0,
    ),
    "f1_macro": make_scorer(
        f1_score,
        average="macro",
        zero_division=0,
    ),
    # With target labels no/yes, sklearn's binary ROC-AUC
    # uses the second sorted class, which is "yes".
    "roc_auc": "roc_auc",
}


def run_cross_validation(model, X, y, cv):

    return cross_validate(
        model,
        X,
        y,
        scoring=SCORING,
        cv=cv,
        n_jobs=1,
        return_train_score=True,
    )


def get_cv_metrics(cv_result):

    metrics = {}

    for metric in [
        "accuracy",
        "f1_yes",
        "recall_yes",
        "f1_macro",
        "roc_auc",
    ]:
        metrics[f"validation_{metric}"] = float(
            np.mean(cv_result[f"test_{metric}"])
        )

        metrics[f"training_{metric}"] = float(
            np.mean(cv_result[f"train_{metric}"])
        )

    metrics["accuracy_gap_pct"] = (
        metrics["training_accuracy"]
        - metrics["validation_accuracy"]
    ) * 100.0

    return metrics


# ================================================================
# 7. MODEL TRAINING AND TIMING
# ================================================================

def fit_with_timing(
    model_name,
    params,
    scaler_type,
    X,
    y,
    repeats,
    random_state=42,
):

    times = []
    pipeline = None

    for _ in range(max(1, repeats)):

        pipeline = build_pipeline(
            model_name,
            params,
            scaler_type,
            random_state,
        )

        start = time.perf_counter()
        pipeline.fit(X, y)
        times.append(time.perf_counter() - start)

    return pipeline, float(np.median(times))


def measure_prediction_ms(
    model,
    X,
    n_samples,
    repeats,
    seed,
):

    sample = X.sample(
        n=min(n_samples, len(X)),
        random_state=seed,
    )

    rows = [
        sample.iloc[[i]]
        for i in range(len(sample))
    ]

    if len(rows) == 0:
        raise ValueError("No rows available for prediction timing.")

    # Warm-up
    for row in rows[:3]:
        model.predict(row)

    per_repeat_ms = []

    for _ in range(max(1, repeats)):

        start = time.perf_counter()

        for row in rows:
            model.predict(row)

        elapsed = time.perf_counter() - start

        per_repeat_ms.append(
            elapsed / len(rows) * 1000.0
        )

    return float(np.median(per_repeat_ms))


def file_size_mb(path):
    return os.path.getsize(path) / (1024 * 1024)


# ================================================================
# 8. NORMALIZATION FOR BALANCED SELECTION
# ================================================================

def normalize_benefit(values):
    """Higher value is better."""

    low = min(values.values())
    high = max(values.values())

    if high - low < 1e-12:
        return {name: 1.0 for name in values}

    return {
        name: (value - low) / (high - low)
        for name, value in values.items()
    }


def normalize_cost(values):
    """Lower value is better."""

    low = min(values.values())
    high = max(values.values())

    if high - low < 1e-12:
        return {name: 1.0 for name in values}

    return {
        name: (high - value) / (high - low)
        for name, value in values.items()
    }


# ================================================================
# 9. BALANCED CHAMPION SELECTION
# ================================================================

def select_champion(results, cfg):

    gap_limit = float(cfg["max_accuracy_gap_pct"])
    weights = cfg["weights"]

    # First apply the generalization safeguard.
    for result in results.values():

        result["eligible"] = bool(
            result["accuracy_gap_pct"] < gap_limit
        )

    eligible = {
        name: result
        for name, result in results.items()
        if result["eligible"]
    }

    fallback_used = False

    # If no model passes the gap rule, use the smallest-gap model(s).
    if not eligible:

        fallback = cfg.get(
            "fallback_if_none_eligible",
            "smallest_gap",
        )

        if fallback == "error":
            raise RuntimeError(
                "No model passed the accuracy-gap requirement."
            )

        fallback_used = True

        smallest_gap = min(
            result["accuracy_gap_pct"]
            for result in results.values()
        )

        eligible = {
            name: result
            for name, result in results.items()
            if abs(
                result["accuracy_gap_pct"] - smallest_gap
            ) < 1e-9
        }

        warnings.warn(
            "No model passed the accuracy-gap rule. "
            "Using the model(s) with the smallest gap."
        )

    # Normalize predictive performance.
    normalized_f1 = normalize_benefit({
        name: result["validation_f1_yes"]
        for name, result in eligible.items()
    })

    normalized_recall = normalize_benefit({
        name: result["validation_recall_yes"]
        for name, result in eligible.items()
    })

    normalized_macro_f1 = normalize_benefit({
        name: result["validation_f1_macro"]
        for name, result in eligible.items()
    })

    normalized_roc_auc = normalize_benefit({
        name: result["validation_roc_auc"]
        for name, result in eligible.items()
    })

    # Normalize deployment costs.
    normalized_size = normalize_cost({
        name: result["model_size_mb"]
        for name, result in eligible.items()
    })

    normalized_training_time = normalize_cost({
        name: result["training_time_seconds"]
        for name, result in eligible.items()
    })

    normalized_prediction_time = normalize_cost({
        name: result["prediction_time_ms"]
        for name, result in eligible.items()
    })

    # Calculate the final weighted score.
    for name, result in eligible.items():

        score = (
            weights["f1_yes"] * normalized_f1[name]
            + weights["recall_yes"] * normalized_recall[name]
            + weights["f1_macro"] * normalized_macro_f1[name]
            + weights["roc_auc"] * normalized_roc_auc[name]
            + weights["model_size_mb"] * normalized_size[name]
            + weights["training_time_seconds"]
            * normalized_training_time[name]
            + weights["prediction_time_ms"]
            * normalized_prediction_time[name]
        )

        result["selection_score"] = float(score)

        result["normalized_metrics"] = {
            "f1_yes": float(normalized_f1[name]),
            "recall_yes": float(normalized_recall[name]),
            "f1_macro": float(normalized_macro_f1[name]),
            "roc_auc": float(normalized_roc_auc[name]),
            "model_size": float(normalized_size[name]),
            "training_time": float(normalized_training_time[name]),
            "prediction_time": float(normalized_prediction_time[name]),
        }

    ranked = sorted(
        eligible,
        key=lambda name: (
            -eligible[name]["selection_score"],
            -eligible[name]["validation_f1_macro"],
            -eligible[name]["validation_roc_auc"],
            name,
        ),
    )

    champion = ranked[0]

    # Add status for every candidate.
    for name, result in results.items():

        if name == champion:
            result["status"] = "champion"

        elif name in eligible:
            result["status"] = "eligible_runner_up"

        else:
            result["status"] = (
                f"rejected_accuracy_gap_>={gap_limit}%"
            )

    for rank, name in enumerate(ranked, start=1):
        results[name]["finalist_rank"] = rank

    explanation = (
        f"{DISPLAY_NAMES[champion]} selected using the balanced "
        f"weighted score. "
        f"{'Smallest-gap fallback was used because no model passed the gap rule. ' if fallback_used else f'The model passed the accuracy-gap rule (< {gap_limit}%). '}"
        f"Predictive performance and deployment efficiency were "
        f"both included in the selection."
    )

    return champion, explanation, fallback_used, ranked


# ================================================================
# 10. COMPARISON REPORTS
# ================================================================

def write_comparison_reports(results, champion):

    rows = []

    for name in MODEL_NAMES:

        result = results[name]

        rows.append({
            "Model": DISPLAY_NAMES[name],
            "Accuracy %": round(
                result["validation_accuracy"] * 100, 2
            ),
            "F1 Yes %": round(
                result["validation_f1_yes"] * 100, 2
            ),
            "Recall Yes %": round(
                result["validation_recall_yes"] * 100, 2
            ),
            "Macro F1 %": round(
                result["validation_f1_macro"] * 100, 2
            ),
            "ROC AUC %": round(
                result["validation_roc_auc"] * 100, 2
            ),
            "Accuracy Gap pp": round(
                result["accuracy_gap_pct"], 2
            ),
            "Size MB": round(
                result["model_size_mb"], 4
            ),
            "Train Time s": round(
                result["training_time_seconds"], 4
            ),
            "Predict ms": round(
                result["prediction_time_ms"], 4
            ),
            "Selection Score": round(
                result.get("selection_score", 0.0), 4
            ),
            "Eligible": (
                "Yes" if result["eligible"] else "No"
            ),
            "Status": result["status"],
        })

    df = pd.DataFrame(rows)

    df.to_csv(
        COMPARISON_CSV_PATH,
        index=False,
    )

    header = "| " + " | ".join(df.columns) + " |"
    separator = "|" + "|".join(
        ["---"] * len(df.columns)
    ) + "|"

    body = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in df.values
    ]

    markdown = "\n".join([
        "# Balanced Model Comparison",
        "",
        header,
        separator,
        *body,
        "",
        f"**Champion:** {DISPLAY_NAMES[champion]}",
        "",
        "**Selection method:** Balanced predictive performance "
        "and deployment efficiency",
        "",
    ])

    COMPARISON_MD_PATH.write_text(
        markdown,
        encoding="utf-8",
    )

    return df


# ================================================================
# 11. MAIN
# ================================================================

def main():

    with open("params.yaml", "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    selection_cfg = config["selection"]
    measurement_cfg = config["measurement"]

    global POSITIVE_LABEL
    POSITIVE_LABEL = str(
        selection_cfg.get("positive_label", "yes")
    )

    max_accuracy_gap = float(
        selection_cfg["max_accuracy_gap_pct"]
    )

    use_penalty = bool(
        selection_cfg.get("gap_penalty_in_search", True)
    )

    penalty_weight = float(
        selection_cfg.get("gap_penalty_weight", 1.0)
    )

    # Load training data only.
    X_train = pd.read_csv(X_TRAIN_PATH)

    y_train = (
        pd.read_csv(Y_TRAIN_PATH)[TARGET]
        .astype(str)
    )

    if set(y_train.unique()) != {"yes", "no"}:
        raise ValueError(
            "Expected target labels 'yes' and 'no'. "
            f"Found: {sorted(y_train.unique().tolist())}"
        )

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    random_state = int(config["random_state"])
    cv_folds = int(config["cv_folds"])
    n_trials = int(config["n_trials"])

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")

    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)

    mlflow.set_experiment(
        config["experiment_name"]
    )

    cv = StratifiedKFold(
        n_splits=cv_folds,
        shuffle=True,
        random_state=random_state,
    )

    results = {}

    # ------------------------------------------------------------
    # Train and evaluate all nine candidates using CV.
    # ------------------------------------------------------------

    for model_name in MODEL_NAMES:

        print(f"\n--- Training {model_name} ---")

        with mlflow.start_run(run_name=model_name):

            mlflow.log_param("model_name", model_name)
            mlflow.log_param("cv_folds", cv_folds)
            mlflow.log_param("random_state", random_state)
            mlflow.log_param(
                "selection_method",
                "balanced_multi_criteria",
            )

            mlflow.log_param(
                "max_accuracy_gap_pct",
                max_accuracy_gap,
            )

            # Sprint 3 Optimized Random Forest uses fixed parameters.
            if model_name == "OptimizedRandomForest":

                scaler_type = "standard"
                best_model_params = dict(
                    OPTIMIZED_RF_PARAMS
                )

                search_start = time.perf_counter()

                candidate = build_pipeline(
                    model_name,
                    best_model_params,
                    scaler_type,
                    random_state,
                )

                cv_result = run_cross_validation(
                    candidate,
                    X_train,
                    y_train,
                    cv,
                )

                search_time = (
                    time.perf_counter() - search_start
                )

                mlflow.log_param(
                    "training_approach",
                    "Fixed Sprint 3 parameters",
                )

            else:

                mlflow.log_param(
                    "training_approach",
                    "Optuna balanced metric optimization",
                )

                mlflow.log_param(
                    "n_trials",
                    n_trials,
                )

                def objective(trial):

                    trial_scaler, trial_params = (
                        suggest_params(model_name, trial)
                    )

                    candidate = build_pipeline(
                        model_name,
                        trial_params,
                        trial_scaler,
                        random_state,
                    )

                    trial_cv = run_cross_validation(
                        candidate,
                        X_train,
                        y_train,
                        cv,
                    )

                    metrics = get_cv_metrics(trial_cv)

                    # Balanced predictive score for Optuna.
                    performance_weight_sum = (
                        selection_cfg["weights"]["f1_yes"]
                        + selection_cfg["weights"]["recall_yes"]
                        + selection_cfg["weights"]["f1_macro"]
                        + selection_cfg["weights"]["roc_auc"]
                    )

                    balanced_score = (
                        selection_cfg["weights"]["f1_yes"]
                        * metrics["validation_f1_yes"]
                        + selection_cfg["weights"]["recall_yes"]
                        * metrics["validation_recall_yes"]
                        + selection_cfg["weights"]["f1_macro"]
                        * metrics["validation_f1_macro"]
                        + selection_cfg["weights"]["roc_auc"]
                        * metrics["validation_roc_auc"]
                    ) / performance_weight_sum

                    objective_value = balanced_score

                    if (
                        use_penalty
                        and metrics["accuracy_gap_pct"]
                        >= max_accuracy_gap
                    ):
                        objective_value -= (
                            penalty_weight
                            * (
                                metrics["accuracy_gap_pct"]
                                - max_accuracy_gap
                                + 1.0
                            )
                            / 100.0
                        )

                    trial.set_user_attr(
                        "balanced_score",
                        float(balanced_score),
                    )

                    trial.set_user_attr(
                        "accuracy_gap_pct",
                        float(metrics["accuracy_gap_pct"]),
                    )

                    with mlflow.start_run(
                        run_name=(
                            f"{model_name}_trial_{trial.number}"
                        ),
                        nested=True,
                    ):

                        mlflow.log_param(
                            "scaler_type",
                            trial_scaler,
                        )

                        mlflow.log_params({
                            key: str(value)
                            for key, value in trial_params.items()
                        })

                        mlflow.log_metric(
                            "balanced_score",
                            float(balanced_score),
                        )

                        mlflow.log_metric(
                            "f1_yes",
                            metrics["validation_f1_yes"],
                        )

                        mlflow.log_metric(
                            "recall_yes",
                            metrics["validation_recall_yes"],
                        )

                        mlflow.log_metric(
                            "f1_macro",
                            metrics["validation_f1_macro"],
                        )

                        mlflow.log_metric(
                            "roc_auc",
                            metrics["validation_roc_auc"],
                        )

                        mlflow.log_metric(
                            "accuracy_gap_pct",
                            metrics["accuracy_gap_pct"],
                        )

                        mlflow.log_metric(
                            "objective_value",
                            float(objective_value),
                        )

                    return float(objective_value)

                study = optuna.create_study(
                    direction="maximize",
                    sampler=optuna.samplers.TPESampler(
                        seed=random_state
                    ),
                )

                search_start = time.perf_counter()

                study.optimize(
                    objective,
                    n_trials=n_trials,
                )

                search_time = (
                    time.perf_counter() - search_start
                )

                scaler_type = study.best_params[
                    "scaler_type"
                ]

                best_model_params = {
                    key: value
                    for key, value in study.best_params.items()
                    if key != "scaler_type"
                }

                mlflow.log_params({
                    f"best_{key}": str(value)
                    for key, value in study.best_params.items()
                })

            # Re-run CV for the selected configuration.
            selected_pipeline = build_pipeline(
                model_name,
                best_model_params,
                scaler_type,
                random_state,
            )

            selected_cv = run_cross_validation(
                selected_pipeline,
                X_train,
                y_train,
                cv,
            )

            metrics = get_cv_metrics(selected_cv)

            # Train final model on all training data.
            final_pipeline, training_time = fit_with_timing(
                model_name,
                best_model_params,
                scaler_type,
                X_train,
                y_train,
                int(
                    measurement_cfg[
                        "training_time_repeats"
                    ]
                ),
                random_state,
            )

            model_path = (
                MODELS_DIR / f"{model_name}.pkl"
            )

            joblib.dump(
                final_pipeline,
                model_path,
            )

            model_size = file_size_mb(model_path)

            prediction_time = measure_prediction_ms(
                final_pipeline,
                X_train,
                int(
                    measurement_cfg[
                        "prediction_n_samples"
                    ]
                ),
                int(
                    measurement_cfg[
                        "prediction_repeats"
                    ]
                ),
                random_state,
            )

            # Log model metrics to MLflow.
            mlflow_metrics = {
                "validation_accuracy": metrics[
                    "validation_accuracy"
                ],
                "validation_f1_yes": metrics[
                    "validation_f1_yes"
                ],
                "validation_recall_yes": metrics[
                    "validation_recall_yes"
                ],
                "validation_f1_macro": metrics[
                    "validation_f1_macro"
                ],
                "validation_roc_auc": metrics[
                    "validation_roc_auc"
                ],
                "training_accuracy": metrics[
                    "training_accuracy"
                ],
                "accuracy_gap_pct": metrics[
                    "accuracy_gap_pct"
                ],
                "model_size_mb": model_size,
                "training_time_seconds": training_time,
                "prediction_time_ms": prediction_time,
                "search_time_seconds": float(search_time),
            }

            mlflow.log_metrics(mlflow_metrics)

            mlflow.log_artifact(
                str(model_path),
                artifact_path="models",
            )

            mlflow.sklearn.log_model(
                final_pipeline,
                name=f"{model_name}_bank_marketing_model",
                serialization_format="cloudpickle",
            )

            results[model_name] = {
                "best_params": {
                    "scaler_type": scaler_type,
                    **best_model_params,
                },
                **metrics,
                "model_size_mb": float(model_size),
                "training_time_seconds": float(training_time),
                "prediction_time_ms": float(prediction_time),
                "search_time_seconds": float(search_time),
                "model_path": str(model_path).replace(
                    "\\", "/"
                ),
            }

            print(
                f"{model_name}: "
                f"Accuracy={metrics['validation_accuracy'] * 100:.2f}% | "
                f"F1_yes={metrics['validation_f1_yes'] * 100:.2f}% | "
                f"Recall_yes={metrics['validation_recall_yes'] * 100:.2f}% | "
                f"Macro_F1={metrics['validation_f1_macro'] * 100:.2f}% | "
                f"ROC_AUC={metrics['validation_roc_auc'] * 100:.2f}% | "
                f"Gap={metrics['accuracy_gap_pct']:.2f}pp | "
                f"Size={model_size:.3f}MB | "
                f"Train={training_time:.3f}s | "
                f"Predict={prediction_time:.3f}ms"
            )

    # ------------------------------------------------------------
    # Select the balanced champion.
    # ------------------------------------------------------------

    champion, explanation, fallback_used, ranked = (
        select_champion(
            results,
            selection_cfg,
        )
    )

    champion_path = MODELS_DIR / "model.pkl"

    shutil.copy2(
        MODELS_DIR / f"{champion}.pkl",
        champion_path,
    )

    champ = results[champion]

    # Keep per-model records at the top level for compatibility.
    selection = dict(results)

    selection["champion"] = {
        "model_name": champion,
        "display_name": DISPLAY_NAMES[champion],

        # Retained for compatibility with existing app code.
        "best_cv_accuracy": champ["validation_accuracy"],

        "best_cv_balanced_score": champ[
            "selection_score"
        ],

        "primary_metric": "balanced_multi_criteria_score",

        "criteria": {
            "validation_accuracy_pct": (
                champ["validation_accuracy"] * 100
            ),
            "validation_f1_yes_pct": (
                champ["validation_f1_yes"] * 100
            ),
            "validation_recall_yes_pct": (
                champ["validation_recall_yes"] * 100
            ),
            "validation_f1_macro_pct": (
                champ["validation_f1_macro"] * 100
            ),
            "validation_roc_auc_pct": (
                champ["validation_roc_auc"] * 100
            ),
            "accuracy_gap_pct": champ[
                "accuracy_gap_pct"
            ],
            "model_size_mb": champ["model_size_mb"],
            "training_time_seconds": champ[
                "training_time_seconds"
            ],
            "prediction_time_ms": champ[
                "prediction_time_ms"
            ],
            "selection_score": champ[
                "selection_score"
            ],
        },

        "explanation": explanation,
    }

    selection["champion_model_path"] = str(
        champion_path
    ).replace("\\", "/")

    selection["selection_policy"] = {
        "method": "balanced_multi_criteria",
        "positive_class": POSITIVE_LABEL,
        "max_accuracy_gap_pct_strictly_below": (
            max_accuracy_gap
        ),
        "weights": selection_cfg["weights"],
        "fallback_used": fallback_used,
        "finalist_ranking": ranked,
        "selection_data": (
            "Training data only using stratified cross-validation. "
            "Test set untouched."
        ),
    }

    with open(
        SELECTION_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            selection,
            file,
            indent=4,
        )

    comparison = write_comparison_reports(
        results,
        champion,
    )

    # Log champion selection to MLflow.
    with mlflow.start_run(
        run_name="champion_selection"
    ):

        mlflow.log_param(
            "champion_model",
            champion,
        )

        mlflow.log_param(
            "selection_method",
            "balanced_multi_criteria",
        )

        mlflow.log_param(
            "fallback_used",
            fallback_used,
        )

        mlflow.log_metrics({
            "champion_selection_score": champ[
                "selection_score"
            ],
            "champion_validation_f1_yes": champ[
                "validation_f1_yes"
            ],
            "champion_validation_recall_yes": champ[
                "validation_recall_yes"
            ],
            "champion_validation_f1_macro": champ[
                "validation_f1_macro"
            ],
            "champion_validation_roc_auc": champ[
                "validation_roc_auc"
            ],
            "champion_accuracy_gap_pct": champ[
                "accuracy_gap_pct"
            ],
            "champion_model_size_mb": champ[
                "model_size_mb"
            ],
            "champion_training_time_seconds": champ[
                "training_time_seconds"
            ],
            "champion_prediction_time_ms": champ[
                "prediction_time_ms"
            ],
        })

        mlflow.log_artifact(
            str(SELECTION_PATH)
        )

        mlflow.log_artifact(
            str(COMPARISON_CSV_PATH)
        )

        mlflow.log_artifact(
            str(COMPARISON_MD_PATH)
        )

    print("\n========== BALANCED MODEL COMPARISON ==========")
    print(comparison.to_string(index=False))

    print(
        f"\nChampion: {DISPLAY_NAMES[champion]}"
    )

    print(explanation)

    print(
        f"\nChampion model saved to: {champion_path}"
    )

    print(
        f"Selection details: {SELECTION_PATH}"
    )

    print(
        f"Comparison reports: {COMPARISON_CSV_PATH} "
        f"/ {COMPARISON_MD_PATH}"
    )


if __name__ == "__main__":
    main()
