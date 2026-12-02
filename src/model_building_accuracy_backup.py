
"""Model building with automated multi-criteria champion selection.

Nine candidates:
1. Logistic Regression
2. Decision Tree
3. SVM
4. Gaussian NB
5. Random Forest
6. Gradient Boosting
7. Logistic Regression + SMOTENC
8. Random Forest + SMOTENC
9. Optimized Random Forest (Sprint 3 parameters)

SMOTENC is applied inside cross-validation folds.
The test set is never read in this file.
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
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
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


# --------------------------------------------------------------------------
# Paths and configuration
# --------------------------------------------------------------------------

X_TRAIN_PATH = Path("data/processed/X_train.csv")
Y_TRAIN_PATH = Path("data/processed/y_train.csv")

MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")

SELECTION_PATH = REPORTS_DIR / "model_selection.json"
COMPARISON_CSV_PATH = REPORTS_DIR / "model_comparison.csv"
COMPARISON_MD_PATH = REPORTS_DIR / "model_comparison.md"

TARGET = "y"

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


# --------------------------------------------------------------------------
# Nine model candidates
# --------------------------------------------------------------------------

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
    "OptimizedRandomForest": "Optimized Random Forest (Sprint 3)",
}


# Sprint 3 best parameters.
# criterion and bootstrap were not explicitly specified in Sprint 3,
# so their sklearn defaults are used.
OPTIMIZED_RF_PARAMS = {
    "n_estimators": 100,
    "min_samples_split": 5,
    "min_samples_leaf": 2,
    "max_features": "log2",
    "max_depth": None,
    "criterion": "gini",
    "bootstrap": True,
}


# --------------------------------------------------------------------------
# Model name helpers
# --------------------------------------------------------------------------

def get_base_model_name(model_name):
    """Return the underlying estimator name for variant candidates."""

    if model_name == "LogisticRegression_SMOTE":
        return "LogisticRegression"

    if model_name == "RandomForest_SMOTE":
        return "RandomForest"

    if model_name == "OptimizedRandomForest":
        return "RandomForest"

    return model_name


def uses_smote(model_name):
    return model_name in [
        "LogisticRegression_SMOTE",
        "RandomForest_SMOTE",
    ]


# --------------------------------------------------------------------------
# Optuna search space
# --------------------------------------------------------------------------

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
                "learning_rate", 0.01, 0.3, log=True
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


# --------------------------------------------------------------------------
# Preprocessing
# --------------------------------------------------------------------------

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
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
            ),
        ),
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

    # First transform categorical features into integer codes.
    # SMOTENC will treat these columns as categorical.
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", scaler),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "encoder",
            OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            ),
        ),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        verbose_feature_names_out=False,
    )

    # Numeric columns come first, categorical columns follow.
    categorical_indices = list(
        range(
            len(NUMERIC_FEATURES),
            len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES),
        )
    )

    sampler = SMOTENC(
        categorical_features=categorical_indices,
        random_state=42,
        k_neighbors=5,
    )

    # Convert the categorical integer codes into one-hot columns
    # after SMOTENC has generated synthetic training observations.
    numeric_indices = list(range(len(NUMERIC_FEATURES)))

    postprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric_indices),
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                categorical_indices,
            ),
        ],
        verbose_feature_names_out=False,
    )

    return preprocessor, sampler, postprocessor


# --------------------------------------------------------------------------
# Pipeline construction
# --------------------------------------------------------------------------

def build_pipeline(
    model_name,
    params,
    scaler_type,
    random_state=42,
):

    base_model = get_base_model_name(model_name)

    # Build estimator.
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

    # SMOTENC candidates use a separate preprocessing pipeline.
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

    # All other candidates use the normal pipeline.
    preprocessor = build_regular_preprocessor(scaler_type)

    return Pipeline([
        ("Preprocessor", preprocessor),
        ("Model", estimator),
    ])


# --------------------------------------------------------------------------
# Measurement helpers
# --------------------------------------------------------------------------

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
            random_state=random_state,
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


# --------------------------------------------------------------------------
# Champion selection
# --------------------------------------------------------------------------

def _normalise(values):

    lo = min(values.values())
    hi = max(values.values())

    if hi - lo < 1e-12:
        return {key: 0.0 for key in values}

    return {
        key: (value - lo) / (hi - lo)
        for key, value in values.items()
    }


def select_champion(results, cfg):

    gap_limit = float(cfg["max_accuracy_gap_pct"])
    tolerance = float(cfg["accuracy_tolerance_pct"])
    weights = cfg["weights"]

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

    if not eligible:

        mode = cfg.get(
            "fallback_if_none_eligible",
            "smallest_gap",
        )

        if mode == "error":
            raise RuntimeError(
                f"No model has an accuracy gap strictly below "
                f"{gap_limit}%."
            )

        warnings.warn(
            "No eligible model; falling back to smallest accuracy gap."
        )

        fallback_used = True
        eligible = dict(results)

    best_val = max(
        result["validation_accuracy_pct"]
        for result in eligible.values()
    )

    if fallback_used:

        smallest_gap = min(
            result["accuracy_gap_pct"]
            for result in eligible.values()
        )

        finalists = {
            name: result
            for name, result in eligible.items()
            if abs(
                result["accuracy_gap_pct"] - smallest_gap
            ) < 1e-9
        }

    else:

        finalists = {
            name: result
            for name, result in eligible.items()
            if best_val - result["validation_accuracy_pct"]
            <= tolerance + 1e-9
        }

    norm_size = _normalise({
        name: result["model_size_mb"]
        for name, result in finalists.items()
    })

    norm_train = _normalise({
        name: result["training_time_seconds"]
        for name, result in finalists.items()
    })

    norm_pred = _normalise({
        name: result["prediction_time_ms"]
        for name, result in finalists.items()
    })

    for name, result in finalists.items():

        result["selection_cost"] = float(
            weights["model_size_mb"] * norm_size[name]
            + weights["training_time_seconds"] * norm_train[name]
            + weights["prediction_time_ms"] * norm_pred[name]
        )

    ranked = sorted(
        finalists,
        key=lambda name: (
            round(finalists[name]["selection_cost"], 12),
            -finalists[name]["validation_accuracy_pct"],
            name,
        ),
    )

    champion = ranked[0]

    for name, result in results.items():

        if name == champion:
            result["status"] = "champion"

        elif name in finalists:
            result["status"] = "finalist_runner_up"

        elif result["eligible"]:
            result["status"] = (
                "eligible_but_below_accuracy_tolerance"
            )

        else:
            result["status"] = (
                f"rejected_accuracy_gap_>={gap_limit}%"
            )

    for rank, name in enumerate(ranked, start=1):
        results[name]["finalist_rank"] = rank

    explanation = (
        f"{DISPLAY_NAMES[champion]} selected: "
        f"{'no model met the gap rule, so smallest gap was used' if fallback_used else f'passed gap rule (< {gap_limit}%)'}; "
        f"{len(finalists)} finalist(s) within {tolerance} pp of best "
        f"validation accuracy ({best_val:.2f}%); "
        f"lowest weighted size/train-time/predict-time cost."
    )

    return champion, explanation, fallback_used, ranked


# --------------------------------------------------------------------------
# Comparison reports
# --------------------------------------------------------------------------

def write_comparison_reports(results, champion):

    rows = []

    for name in MODEL_NAMES:

        result = results[name]

        rows.append({
            "Model": DISPLAY_NAMES[name],
            "Size MB": round(result["model_size_mb"], 4),
            "Train time s": round(
                result["training_time_seconds"], 4
            ),
            "Predict ms": round(
                result["prediction_time_ms"], 4
            ),
            "Train acc %": round(
                result["training_accuracy_pct"], 2
            ),
            "Val acc %": round(
                result["validation_accuracy_pct"], 2
            ),
            "Gap %": round(
                result["accuracy_gap_pct"], 2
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
    separator = "|" + "|".join(["---"] * len(df.columns)) + "|"

    body = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in df.values
    ]

    markdown = "\n".join([
        "# Model Comparison",
        "",
        header,
        separator,
        *body,
        "",
        f"**Champion:** {DISPLAY_NAMES[champion]}",
        "",
    ])

    COMPARISON_MD_PATH.write_text(
        markdown,
        encoding="utf-8",
    )

    return df


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():

    with open("params.yaml", "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    selection_cfg = config["selection"]
    measurement_cfg = config["measurement"]

    gap_limit = float(
        selection_cfg["max_accuracy_gap_pct"]
    )

    use_penalty = bool(
        selection_cfg.get("gap_penalty_in_search", True)
    )

    penalty_weight = float(
        selection_cfg.get("gap_penalty_weight", 1.0)
    )

    X_train = pd.read_csv(X_TRAIN_PATH)

    y_train = pd.read_csv(Y_TRAIN_PATH)[TARGET].astype(str)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    random_state = int(config["random_state"])
    cv_folds = int(config["cv_folds"])
    n_trials = int(config["n_trials"])

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")

    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)

    mlflow.set_experiment(config["experiment_name"])

    results = {}

    # --------------------------------------------------------------
    # Train and evaluate all nine candidates.
    # --------------------------------------------------------------

    for model_name in MODEL_NAMES:

        print(f"\n--- Training {model_name} ---")

        with mlflow.start_run(run_name=model_name):

            mlflow.log_param("model_name", model_name)
            mlflow.log_param("cv_folds", cv_folds)
            mlflow.log_param("random_state", random_state)
            mlflow.log_param("max_accuracy_gap_pct", gap_limit)

            cv = StratifiedKFold(
                n_splits=cv_folds,
                shuffle=True,
                random_state=random_state,
            )

            # ------------------------------------------------------
            # Candidate 9: fixed Sprint 3 Optimized Random Forest.
            # ------------------------------------------------------

            if model_name == "OptimizedRandomForest":

                scaler_type = "standard"
                best_model_params = dict(OPTIMIZED_RF_PARAMS)

                candidate = build_pipeline(
                    model_name,
                    best_model_params,
                    scaler_type,
                    random_state=random_state,
                )

                search_start = time.perf_counter()

                cv_result = cross_validate(
                    candidate,
                    X_train,
                    y_train,
                    scoring="accuracy",
                    cv=cv,
                    n_jobs=1,
                    return_train_score=True,
                )

                search_time = (
                    time.perf_counter() - search_start
                )

                best_cv_val_acc = float(
                    cv_result["test_score"].mean()
                )

                mlflow.log_param(
                    "training_approach",
                    "Fixed Sprint 3 parameters",
                )

                mlflow.log_params({
                    f"best_{key}": str(value)
                    for key, value in best_model_params.items()
                })

            # ------------------------------------------------------
            # Other eight candidates: Optuna optimization.
            # ------------------------------------------------------

            else:

                mlflow.log_param(
                    "training_approach",
                    "Optuna optimization",
                )

                mlflow.log_param("n_trials", n_trials)

                def objective(trial):

                    scaler_type, model_params = suggest_params(
                        model_name,
                        trial,
                    )

                    candidate = build_pipeline(
                        model_name,
                        model_params,
                        scaler_type,
                        random_state=random_state,
                    )

                    cv_result = cross_validate(
                        candidate,
                        X_train,
                        y_train,
                        scoring="accuracy",
                        cv=cv,
                        n_jobs=1,
                        return_train_score=True,
                    )

                    val_acc = float(
                        cv_result["test_score"].mean()
                    )

                    train_acc = float(
                        cv_result["train_score"].mean()
                    )

                    gap_pct = (
                        train_acc - val_acc
                    ) * 100.0

                    objective_value = val_acc

                    if use_penalty and gap_pct >= gap_limit:

                        objective_value -= (
                            penalty_weight
                            * (gap_pct - gap_limit + 1.0)
                            / 100.0
                        )

                    trial.set_user_attr(
                        "cv_validation_accuracy",
                        val_acc,
                    )

                    trial.set_user_attr(
                        "cv_training_accuracy",
                        train_acc,
                    )

                    trial.set_user_attr(
                        "cv_gap_pct",
                        gap_pct,
                    )

                    with mlflow.start_run(
                        run_name=(
                            f"{model_name}_trial_{trial.number}"
                        ),
                        nested=True,
                    ):

                        mlflow.log_param(
                            "scaler_type",
                            scaler_type,
                        )

                        mlflow.log_params({
                            key: str(value)
                            for key, value in model_params.items()
                        })

                        mlflow.log_metric(
                            "cv_accuracy",
                            val_acc,
                        )

                        mlflow.log_metric(
                            "cv_train_accuracy",
                            train_acc,
                        )

                        mlflow.log_metric(
                            "cv_gap_pct",
                            gap_pct,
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

                scaler_type = study.best_params["scaler_type"]

                best_model_params = {
                    key: value
                    for key, value in study.best_params.items()
                    if key != "scaler_type"
                }

                best_cv_val_acc = float(
                    study.best_trial.user_attrs[
                        "cv_validation_accuracy"
                    ]
                )

                mlflow.log_params({
                    f"best_{key}": str(value)
                    for key, value in study.best_params.items()
                })

            # ------------------------------------------------------
            # Final model training and measurements.
            # ------------------------------------------------------

            final_pipeline, train_time = fit_with_timing(
                model_name,
                best_model_params,
                scaler_type,
                X_train,
                y_train,
                int(
                    measurement_cfg["training_time_repeats"]
                ),
                random_state=random_state,
            )

            model_path = MODELS_DIR / f"{model_name}.pkl"

            joblib.dump(
                final_pipeline,
                model_path,
            )

            size_mb = file_size_mb(model_path)

            train_acc_pct = (
                100.0
                * accuracy_score(
                    y_train,
                    final_pipeline.predict(X_train),
                )
            )

            val_acc_pct = 100.0 * best_cv_val_acc

            gap_pct = train_acc_pct - val_acc_pct

            pred_ms = measure_prediction_ms(
                final_pipeline,
                X_train,
                int(
                    measurement_cfg["prediction_n_samples"]
                ),
                int(
                    measurement_cfg["prediction_repeats"]
                ),
                random_state,
            )

            mlflow.log_metrics({
                "best_cv_accuracy": best_cv_val_acc,
                "training_accuracy_pct": train_acc_pct,
                "validation_accuracy_pct": val_acc_pct,
                "accuracy_gap_pct": gap_pct,
                "model_size_mb": size_mb,
                "training_time_seconds": train_time,
                "prediction_time_ms": pred_ms,
                "search_time_seconds": float(search_time),
            })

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
                "model_size_mb": float(size_mb),
                "training_time_seconds": float(train_time),
                "prediction_time_ms": float(pred_ms),
                "training_accuracy_pct": float(train_acc_pct),
                "validation_accuracy_pct": float(val_acc_pct),
                "accuracy_gap_pct": float(gap_pct),
                "search_time_seconds": float(search_time),
                "model_path": str(model_path).replace("\\", "/"),
            }

            print(
                f"{model_name}: "
                f"val={val_acc_pct:.2f}% "
                f"train={train_acc_pct:.2f}% "
                f"gap={gap_pct:.2f}pp "
                f"size={size_mb:.3f}MB "
                f"fit={train_time:.3f}s "
                f"predict={pred_ms:.3f}ms"
            )

    # --------------------------------------------------------------
    # Champion selection.
    # --------------------------------------------------------------

    champion, explanation, fallback_used, ranked = (
        select_champion(results, selection_cfg)
    )

    champion_path = MODELS_DIR / "model.pkl"

    shutil.copy2(
        MODELS_DIR / f"{champion}.pkl",
        champion_path,
    )

    champ = results[champion]

    selection = dict(results)

    selection["champion"] = {
        "model_name": champion,
        "best_cv_accuracy": (
            champ["validation_accuracy_pct"] / 100.0
        ),
        "display_name": DISPLAY_NAMES[champion],
        "criteria": {
            "model_size_mb": champ["model_size_mb"],
            "training_time_seconds": champ["training_time_seconds"],
            "prediction_time_ms": champ["prediction_time_ms"],
            "training_accuracy_pct": champ["training_accuracy_pct"],
            "validation_accuracy_pct": champ["validation_accuracy_pct"],
            "accuracy_gap_pct": champ["accuracy_gap_pct"],
        },
        "explanation": explanation,
    }

    selection["champion_model_path"] = str(
        champion_path
    ).replace("\\", "/")

    selection["selection_policy"] = {
        "max_accuracy_gap_pct (strictly below)": gap_limit,
        "accuracy_tolerance_pct": float(
            selection_cfg["accuracy_tolerance_pct"]
        ),
        "weights": selection_cfg["weights"],
        "fallback_used": fallback_used,
        "finalist_ranking": ranked,
        "selection_data": (
            "Training data only (CV validation); test set untouched"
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

    with mlflow.start_run(run_name="champion_selection"):

        mlflow.log_param(
            "champion_model",
            champion,
        )

        mlflow.log_param(
            "fallback_used",
            fallback_used,
        )

        mlflow.log_metrics({
            "champion_validation_accuracy_pct": (
                champ["validation_accuracy_pct"]
            ),
            "champion_accuracy_gap_pct": (
                champ["accuracy_gap_pct"]
            ),
            "champion_model_size_mb": (
                champ["model_size_mb"]
            ),
            "champion_training_time_seconds": (
                champ["training_time_seconds"]
            ),
            "champion_prediction_time_ms": (
                champ["prediction_time_ms"]
            ),
        })

        mlflow.log_artifact(str(SELECTION_PATH))
        mlflow.log_artifact(str(COMPARISON_CSV_PATH))
        mlflow.log_artifact(str(COMPARISON_MD_PATH))

    print("\n=== Model comparison ===")

    print(
        comparison.drop(columns=["Status"]).to_string(
            index=False
        )
    )

    print(f"\nChampion: {DISPLAY_NAMES[champion]}")
    print(explanation)

    print(f"Champion model saved to: {champion_path}")
    print(f"Selection details: {SELECTION_PATH}")

    print(
        f"Comparison report: "
        f"{COMPARISON_CSV_PATH} / {COMPARISON_MD_PATH}"
    )


if __name__ == "__main__":
    main()
