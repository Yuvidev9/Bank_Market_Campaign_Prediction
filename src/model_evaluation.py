
"""
Final evaluation of the automatically selected champion on the untouched
test set.

Champion selection happens in model_building.py using training data only.
This script evaluates the selected champion and reports other models
for comparison. Test metrics never change the champion.
"""

from pathlib import Path
import json
import os

import joblib
import mlflow
import pandas as pd
import yaml

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


# ============================================================
# PROJECT PATHS
# ============================================================

X_TEST_PATH = Path("data/processed/X_test.csv")
Y_TEST_PATH = Path("data/processed/y_test.csv")

SELECTION_PATH = Path("reports/model_selection.json")
COMPARISON_CSV_PATH = Path("reports/model_comparison.csv")

METRICS_PATH = Path("reports/metrics.json")
DETAILS_PATH = Path("reports/evaluation_details.json")

TARGET = "y"


# All nine models trained in model_building.py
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


# ============================================================
# MODEL EVALUATION
# ============================================================

def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)

    result = {
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),

        "precision_macro": float(
            precision_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0
            )
        ),

        "recall_macro": float(
            recall_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0
            )
        ),

        "f1_macro": float(
            f1_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0
            )
        ),

        "precision_yes": float(
            precision_score(
                y_test,
                predictions,
                pos_label="yes",
                zero_division=0
            )
        ),

        "recall_yes": float(
            recall_score(
                y_test,
                predictions,
                pos_label="yes",
                zero_division=0
            )
        ),

        "f1_yes": float(
            f1_score(
                y_test,
                predictions,
                pos_label="yes",
                zero_division=0
            )
        ),
    }

    # ROC-AUC using the probability of the positive class
    if hasattr(model, "predict_proba"):

        classes = [str(c) for c in model.classes_]

        if "yes" in classes:

            yes_idx = classes.index("yes")

            y_binary = (y_test == "yes").astype(int)

            probabilities = model.predict_proba(X_test)[:, yes_idx]

            result["roc_auc"] = float(
                roc_auc_score(y_binary, probabilities)
            )

        else:
            result["roc_auc"] = 0.0

    else:
        result["roc_auc"] = 0.0

    return result


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

def detailed_report(model, X_test, y_test):

    predictions = model.predict(X_test)

    return classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0
    )


# ============================================================
# MAIN FUNCTION
# ============================================================

def main():

    # --------------------------------------------------------
    # 1. Load configuration
    # --------------------------------------------------------

    with open("params.yaml", "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    # --------------------------------------------------------
    # 2. Load untouched test data
    # --------------------------------------------------------

    X_test = pd.read_csv(X_TEST_PATH)

    y_test = pd.read_csv(Y_TEST_PATH)[TARGET].astype(str)

    print("\nTest dataset loaded successfully.")
    print("Test records:", len(X_test))

    # --------------------------------------------------------
    # 3. Load champion selection information
    # --------------------------------------------------------

    with open(SELECTION_PATH, "r", encoding="utf-8") as file:
        selection = json.load(file)

    champion_info = selection["champion"]

    champion_name = champion_info["model_name"]

    champion_path = Path(selection["champion_model_path"])

    champion = joblib.load(champion_path)

    criteria = champion_info["criteria"]

    policy = selection["selection_policy"]

    # Individual model's training metrics
    champion_training_info = selection[champion_name]

    training_accuracy_pct = (
        champion_training_info["training_accuracy"] * 100
    )

    validation_accuracy_pct = criteria["validation_accuracy_pct"]

    accuracy_gap_pct = criteria["accuracy_gap_pct"]

    # --------------------------------------------------------
    # 4. Evaluate all nine models on the test set
    # --------------------------------------------------------

    print("\nEvaluating all models on the test dataset...")

    all_results = {}

    for model_name in MODEL_NAMES:

        model_path = Path("models") / f"{model_name}.pkl"

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found: {model_path}"
            )

        model = joblib.load(model_path)

        all_results[model_name] = evaluate_model(
            model,
            X_test,
            y_test
        )

        print(
            f"{model_name}: "
            f"Accuracy={all_results[model_name]['accuracy'] * 100:.2f}% | "
            f"F1_yes={all_results[model_name]['f1_yes'] * 100:.2f}% | "
            f"Recall_yes={all_results[model_name]['recall_yes'] * 100:.2f}%"
        )

    # --------------------------------------------------------
    # 5. Evaluate selected champion
    # --------------------------------------------------------

    champion_metrics = evaluate_model(
        champion,
        X_test,
        y_test
    )

    test_accuracy_pct = champion_metrics["accuracy"] * 100

    test_vs_validation_gap_pct = (
        validation_accuracy_pct - test_accuracy_pct
    )

    # --------------------------------------------------------
    # 6. Prepare metrics.json
    # --------------------------------------------------------

    metrics = {

        # Champion test metrics
        "accuracy": champion_metrics["accuracy"],

        "precision_macro": champion_metrics["precision_macro"],

        "recall_macro": champion_metrics["recall_macro"],

        "f1_macro": champion_metrics["f1_macro"],

        "precision_yes": champion_metrics["precision_yes"],

        "recall_yes": champion_metrics["recall_yes"],

        "f1_yes": champion_metrics["f1_yes"],

        "roc_auc": champion_metrics["roc_auc"],

        # Training and validation information
        "champion_cv_accuracy": champion_info["best_cv_accuracy"],

        "champion_cv_balanced_score": champion_info[
            "best_cv_balanced_score"
        ],

        "champion_training_accuracy_pct": training_accuracy_pct,

        "champion_validation_accuracy_pct": validation_accuracy_pct,

        "champion_f1_yes_pct": criteria["validation_f1_yes_pct"],

        "champion_recall_yes_pct": criteria["validation_recall_yes_pct"],

        "champion_f1_macro_pct": criteria["validation_f1_macro_pct"],

        "champion_roc_auc_pct": criteria["validation_roc_auc_pct"],

        "champion_accuracy_gap_pct": accuracy_gap_pct,

        # Deployment efficiency
        "champion_model_size_mb": criteria["model_size_mb"],

        "champion_training_time_seconds": criteria[
            "training_time_seconds"
        ],

        "champion_prediction_time_ms": criteria[
            "prediction_time_ms"
        ],

        # Generalization comparison
        "test_vs_validation_gap_pct": test_vs_validation_gap_pct,
    }

    # --------------------------------------------------------
    # 7. Prepare evaluation_details.json
    # --------------------------------------------------------

    selection_comparison = {}

    for model_name in MODEL_NAMES:

        model_info = selection[model_name]

        selection_comparison[model_name] = {

            "training_accuracy": model_info["training_accuracy"],

            "validation_accuracy": model_info["validation_accuracy"],

            "training_f1_yes": model_info["training_f1_yes"],

            "validation_f1_yes": model_info["validation_f1_yes"],

            "training_recall_yes": model_info["training_recall_yes"],

            "validation_recall_yes": model_info["validation_recall_yes"],

            "training_f1_macro": model_info["training_f1_macro"],

            "validation_f1_macro": model_info["validation_f1_macro"],

            "training_roc_auc": model_info["training_roc_auc"],

            "validation_roc_auc": model_info["validation_roc_auc"],

            "accuracy_gap_pct": model_info["accuracy_gap_pct"],

            "model_size_mb": model_info["model_size_mb"],

            "training_time_seconds": model_info["training_time_seconds"],

            "prediction_time_ms": model_info["prediction_time_ms"],

            "eligible": model_info["eligible"],

            "selection_score": model_info["selection_score"],

            "status": model_info["status"],

            "finalist_rank": model_info["finalist_rank"],
        }

    details = {

        "champion_model": champion_name,

        "champion_display_name": champion_info["display_name"],

        "selection_method": policy["method"],

        "selection_basis": (
            "Balanced multi-criteria selection using training data only. "
            "The model was selected using positive-class F1, positive-class "
            "recall, macro F1, ROC-AUC, model size, training time and "
            "prediction time, subject to the accuracy-gap rule."
        ),

        "selection_explanation": champion_info["explanation"],

        "selection_policy": policy,

        "champion_training_information": champion_training_info,

        "selection_comparison": selection_comparison,

        # Test results for comparison only
        "all_models_test_metrics": all_results,

        "champion_test_metrics": champion_metrics,

        "champion_classification_report": detailed_report(
            champion,
            X_test,
            y_test
        ),
    }

    # --------------------------------------------------------
    # 8. Save evaluation reports
    # --------------------------------------------------------

    METRICS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(METRICS_PATH, "w", encoding="utf-8") as file:

        json.dump(metrics, file, indent=4)

    with open(DETAILS_PATH, "w", encoding="utf-8") as file:

        json.dump(details, file, indent=4)

    print("\nEvaluation reports saved successfully.")

    # --------------------------------------------------------
    # 9. MLflow logging
    # --------------------------------------------------------

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", None)

    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)

    mlflow.set_experiment(config["experiment_name"])

    with mlflow.start_run(run_name="champion_evaluation"):

        mlflow.log_param(
            "champion_model",
            champion_name
        )

        mlflow.log_param(
            "selection_method",
            policy["method"]
        )

        mlflow.log_param(
            "positive_class",
            policy["positive_class"]
        )

        mlflow.log_metrics({

            "test_accuracy": champion_metrics["accuracy"],

            "test_precision_macro": champion_metrics["precision_macro"],

            "test_recall_macro": champion_metrics["recall_macro"],

            "test_f1_macro": champion_metrics["f1_macro"],

            "test_precision_yes": champion_metrics["precision_yes"],

            "test_recall_yes": champion_metrics["recall_yes"],

            "test_f1_yes": champion_metrics["f1_yes"],

            "test_roc_auc": champion_metrics["roc_auc"],

            "champion_training_accuracy_pct": training_accuracy_pct,

            "champion_validation_accuracy_pct": validation_accuracy_pct,

            "champion_accuracy_gap_pct": accuracy_gap_pct,

            "champion_model_size_mb": criteria["model_size_mb"],

            "champion_training_time_seconds": criteria[
                "training_time_seconds"
            ],

            "champion_prediction_time_ms": criteria[
                "prediction_time_ms"
            ],
        })

        mlflow.log_artifact(str(METRICS_PATH))

        mlflow.log_artifact(str(DETAILS_PATH))

        mlflow.log_artifact(str(SELECTION_PATH))

        if COMPARISON_CSV_PATH.exists():

            mlflow.log_artifact(str(COMPARISON_CSV_PATH))

    # --------------------------------------------------------
    # 10. Final output
    # --------------------------------------------------------

    print("\n" + "=" * 60)

    print("FINAL CHAMPION EVALUATION")

    print("=" * 60)

    print("Champion model:", champion_name)

    print("Display name:", champion_info["display_name"])

    print("Why:", champion_info["explanation"])

    print(
        f"Training accuracy: {training_accuracy_pct:.2f}%"
    )

    print(
        f"Validation accuracy: {validation_accuracy_pct:.2f}%"
    )

    print(
        f"Accuracy gap: {accuracy_gap_pct:.2f} pp"
    )

    print(
        f"Test accuracy: {champion_metrics['accuracy']:.4f}"
    )

    print(
        f"Test precision (yes): {champion_metrics['precision_yes']:.4f}"
    )

    print(
        f"Test recall (yes): {champion_metrics['recall_yes']:.4f}"
    )

    print(
        f"Test F1 (yes): {champion_metrics['f1_yes']:.4f}"
    )

    print(
        f"Test F1 macro: {champion_metrics['f1_macro']:.4f}"
    )

    print(
        f"Test ROC-AUC: {champion_metrics['roc_auc']:.4f}"
    )

    print("\nMetrics saved to:", METRICS_PATH)

    print("Details saved to:", DETAILS_PATH)

    print("=" * 60)


if __name__ == "__main__":
    main()
