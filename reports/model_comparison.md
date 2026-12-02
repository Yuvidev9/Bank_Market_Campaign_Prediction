# Balanced Model Comparison

| Model | Accuracy % | F1 Yes % | Recall Yes % | Macro F1 % | ROC AUC % | Accuracy Gap pp | Size MB | Train Time s | Predict ms | Selection Score | Eligible | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 89.24 | 27.67 | 17.58 | 60.93 | 76.3 | 0.07 | 0.0067 | 0.3847 | 4.8036 | 0.3867 | Yes | eligible_runner_up |
| Decision Tree | 88.73 | 35.15 | 26.12 | 64.49 | 74.12 | 1.99 | 0.098 | 0.4265 | 4.7517 | 0.5635 | Yes | eligible_runner_up |
| SVM (Linear) | 89.24 | 29.86 | 19.57 | 62.02 | 75.97 | 0.06 | 0.0096 | 0.6776 | 7.7063 | 0.4346 | Yes | eligible_runner_up |
| Gaussian NB | 83.32 | 38.69 | 44.95 | 64.52 | 73.72 | 0.0 | 0.0077 | 0.2574 | 5.183 | 0.6733 | Yes | eligible_runner_up |
| Random Forest | 89.44 | 27.56 | 17.18 | 60.93 | 79.44 | 0.48 | 16.1537 | 2.2253 | 32.0143 | 0.3291 | Yes | eligible_runner_up |
| Gradient Boosting | 89.38 | 35.95 | 25.48 | 65.08 | 79.18 | 1.32 | 0.1267 | 0.5645 | 8.3691 | 0.7096 | Yes | champion |
| Logistic Regression + SMOTENC | 71.38 | 34.43 | 64.22 | 58.06 | 74.81 | 0.07 | 0.8011 | 2.7718 | 6.7891 | 0.503 | Yes | eligible_runner_up |
| Random Forest + SMOTENC | 83.44 | 42.73 | 52.8 | 66.53 | 76.82 | 1.41 | 21.984 | 6.3266 | 29.9029 | 0.6972 | Yes | eligible_runner_up |
| Optimized Random Forest  | 89.48 | 30.43 | 19.66 | 62.37 | 78.76 | 2.97 | 41.0412 | 1.1496 | 17.7579 | 0.3922 | Yes | eligible_runner_up |

**Champion:** Gradient Boosting

**Selection method:** Balanced predictive performance and deployment efficiency
