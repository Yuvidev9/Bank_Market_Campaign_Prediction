# Bank Marketing Campaign Prediction – End-to-End MLOps

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![DVC](https://img.shields.io/badge/DVC-Pipeline-945DD6?logo=dvc&logoColor=white)](https://dvc.org/)
[![MLflow](https://img.shields.io/badge/MLflow-Experiment%20Tracking-0194E2?logo=mlflow&logoColor=white)](https://mlflow.org/)
[![Optuna](https://img.shields.io/badge/Optuna-Hyperparameter%20Optimization-2882C7)](https://optuna.org/)
[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![GitHub Actions](https://img.shields.io/badge/GitHub%20Actions-CI%2FCD-2088FF?logo=githubactions&logoColor=white)](https://github.com/features/actions)

An end-to-end Machine Learning Operations (MLOps) project that predicts whether a bank customer will subscribe to a term deposit. The project demonstrates data preparation, feature engineering, model comparison, hyperparameter optimization, experiment tracking, model evaluation, deployment with Streamlit and Docker, automated testing, and production data-drift monitoring.

## Project objective

Bank marketing campaigns involve contacting customers to promote term-deposit products. The objective is to build a classification system that estimates the likelihood of a customer subscribing, helping campaign teams prioritize customer outreach.

The target column is `y` (yes/no). The project treats this as a binary classification problem. The model output is a prediction based on the customer information supplied to the application; it is not a guarantee of customer behavior.

## System architecture

```mermaid
flowchart TD
    A["Raw bank marketing data"] --> B["Data ingestion and validation"]
    B --> C["Data preprocessing and train/test split"]
    C --> D["Feature engineering"]
    D --> E["DVC-managed training data"]
    E --> F["Train and compare 9 candidate models"]
    F --> G["Optuna tuning, cross-validation and MLflow tracking"]
    G --> H["Champion selection"]
    H --> I["Independent test-set evaluation"]
    H --> J["Streamlit application"]
    J --> K["Prediction logging"]
    K --> L["Data drift analysis"]
    L --> M["JSON, HTML and Markdown reports"]
    M --> N["Scheduled GitHub Actions workflow"]
    N --> O["Drift decision and conditional retraining"]
    O --> F
    P["GitHub Actions CI"] --> Q["dvc repro"]
    Q --> R["pytest and quality gates"]
    R --> S["Docker build and smoke test"]
    S --> T["Optional Docker Hub publishing"]
```

## Repository structure

```text
.
├── .dvc/                         # DVC configuration and cache metadata
├── .github/workflows/
│   ├── main.yaml                 # CI: DVC pipeline, tests, quality gate, Docker
│   └── scheduled_drift_retrain.yaml
├── data/
│   ├── raw/                      # Source dataset
│   ├── ingested/                 # Validated data
│   ├── processed/                # Train/test and engineered feature files
│   └── monitoring/               # Local prediction logs (not committed)
├── models/                       # DVC-managed model artifacts
├── notebooks/                    # Exploratory and development notebooks
├── reports/                      # Metrics and generated monitoring reports
├── src/
│   ├── data_ingestion.py
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── model_building.py
│   ├── model_evaluation.py
│   └── monitor_drift.py
├── tests/                        # Pytest tests
├── app.py                        # Streamlit application
├── Dockerfile
├── dvc.yaml                      # Five-stage DVC pipeline
├── dvc.lock
├── params.yaml
├── requirements.txt              # Serving dependencies
└── requirements-dvc.txt           # Training, DVC and test dependencies
```

Generated model files and `reports/model_selection.json` are produced by the DVC pipeline. They are DVC-managed outputs and may not appear as ordinary source files in the GitHub repository. Run `dvc repro` after setting up the project to generate the required artifacts.

## Data and pipeline

The pipeline is defined in `dvc.yaml` and contains five stages:

1. **Data ingestion** – validates and prepares the raw bank marketing data. The ingestion script removes the `duration` feature to avoid using information that is only known after a call has taken place.
2. **Data preprocessing** – handles data preparation, duplicate removal and stratified train/test splitting.
3. **Feature engineering** – creates the `previously_contacted` feature and separates features from the target.
4. **Model building** – trains and compares candidate models, performs hyperparameter optimization and selects a champion using the configured selection policy.
5. **Model evaluation** – evaluates the selected champion on the held-out test set and writes evaluation metrics and details.

Run the complete pipeline with:

```bash
dvc repro
```

DVC checks stage dependencies and cached outputs. If inputs have not changed, it can skip stages that are already up to date.

## Model development and selection

The current `src/model_building.py` defines **nine candidate model configurations**:

1. Logistic Regression
2. Decision Tree
3. Linear Support Vector Machine (SVM)
4. Gaussian Naive Bayes
5. Random Forest
6. Gradient Boosting (HistGradientBoostingClassifier)
7. Logistic Regression with SMOTENC
8. Random Forest with SMOTENC
9. Optimized Random Forest

Optuna is used for hyperparameter optimization. The training workflow uses stratified cross-validation and MLflow for experiment tracking. The test set is kept out of model training and champion selection, then used by `src/model_evaluation.py` for final evaluation.

The champion is selected using the configured selection policy in `params.yaml`, rather than choosing a model based only on accuracy. The application reads the generated model-selection artifact to display the active champion. Therefore, the champion name can change when the pipeline is rerun; it should not be hard-coded in this README.

## Latest committed test-set metrics

The following values are read from the repository's current `reports/metrics.json`. They describe the champion recorded by that evaluation artifact and should be refreshed whenever a new DVC evaluation is committed.

| Metric | Value |
|---|---:|
| Accuracy | 89.00% |
| Precision (macro) | 73.85% |
| Recall (macro) | 61.10% |
| F1 score (macro) | 64.22% |
| Precision (yes class) | 56.99% |
| Recall (yes class) | 24.67% |
| F1 score (yes class) | 34.43% |
| ROC-AUC | 80.41% |

**Note:** Accuracy alone does not describe performance on the minority `yes` class. The positive-class precision, recall and F1 score are included to make that trade-off visible. The cross-validation values stored in the same file are validation results and must not be presented as held-out test metrics.

## CI/CD with GitHub Actions

The `.github/workflows/main.yaml` workflow runs on pushes and pull requests targeting `main`, and can also be started manually.

The main workflow order is:

1. Check out the repository and install dependencies from `requirements-dvc.txt`.
2. Run `dvc repro` to generate the datasets, models and reports required by later steps.
3. Run `pytest tests/ -v`.
4. Display DVC metrics and run the configured drift-monitoring baseline command.
5. Apply the model quality gate (minimum test accuracy, maximum accuracy gap and fallback-selection check).
6. Upload model and report artifacts.
7. Build the Docker image and run a container health-check smoke test.

Running DVC before pytest is important because the tests may need files generated by the DVC pipeline.

### Docker Hub publishing

The Docker workflow always builds and smoke-tests the image when the Docker job runs. **Pushing the image to Docker Hub is conditional**: both GitHub repository secrets must be configured:

- `DOCKERHUB_USERNAME`
- `DOCKERHUB_TOKEN`

Publishing is performed for a push event when both secrets are available. Without them, the workflow can still build and smoke-test the Docker image, but it skips the Docker Hub login and push steps.

## Streamlit application

Start the application locally after running the DVC pipeline:

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501).

The application contains three main areas:

- **Live Prediction** – enter customer attributes and receive a term-deposit subscription prediction and probability information. Prediction inputs are logged for monitoring.
- **Model Lineage & Metrics** – view the active champion, model-selection information and evaluation metrics when the DVC-generated reports are available.
- **Data Drift & Monitoring** – run a drift check on logged inference records against the reference training data and view the generated drift report.

The drift-check interface requires sufficient real prediction records. Make predictions in the Live Prediction tab before running a drift check.

## Data drift monitoring and continuous training

`src/monitor_drift.py` compares production inference inputs with the reference training data:

- Numeric features are checked using the Kolmogorov–Smirnov (KS) test.
- Categorical features are checked using a Chi-Square test.
- A dataset-level drift decision is based on the share of features flagged as drifted. The script's default threshold is **20%** unless a different value is passed by the caller.

The monitoring script generates:

- `reports/drift_report.json`
- `reports/drift_report.html`
- `reports/drift_alert.md`

The `.github/workflows/scheduled_drift_retrain.yaml` workflow can run on its weekly schedule or manually. It performs drift analysis, can create a GitHub issue when drift is detected, and can trigger the DVC pipeline when drift is detected or a manual force-retrain input is selected. A quality gate is applied before the workflow commits refreshed artifacts.

An optional Slack/Discord webhook can be configured with the `ALERT_WEBHOOK_URL` GitHub secret. Without a webhook URL, the workflow can still generate the drift report and GitHub issue alert.

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/Yuvidev9/Bank_Market_Campaign_Prediction.git
cd Bank_Market_Campaign_Prediction
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements-dvc.txt
```

### 4. Reproduce the pipeline and run tests

```bash
dvc repro
pytest tests/ -v
```

### 5. Launch the application

```bash
streamlit run app.py
```

## Docker

The Dockerfile uses Python 3.11 slim, installs the serving dependencies, copies the Streamlit app and required runtime artifacts, and runs the application as a non-root user.

Build and run the image after the model and reference-data artifacts have been generated:

```bash
docker build -t bank-marketing-mlops-app:latest .
docker run -d -p 8501:8501 --name bank-marketing-app bank-marketing-mlops-app:latest
```

Open [http://localhost:8501](http://localhost:8501). Check container status with:

```bash
docker ps
docker logs bank-marketing-app
```

## Tools and technologies

- **Language:** Python
- **Data processing:** Pandas, NumPy
- **Machine learning:** scikit-learn, imbalanced-learn
- **Hyperparameter optimization:** Optuna
- **Experiment tracking:** MLflow
- **Pipeline and data versioning:** DVC
- **Testing:** pytest
- **Application:** Streamlit
- **Containerization:** Docker
- **Automation:** GitHub Actions

## License

This project is available under the MIT License.
