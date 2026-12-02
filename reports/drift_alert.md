# 🚨 **HIGH PRIORITY: PRODUCTION DATA DRIFT DETECTED**

### 📊 Monitoring Summary
- **Evaluation Timestamp:** `2026-12-02T15:21:42.304780+00:00`
- **Drifted Features:** **16 of 16** (100.0%)
- **Dataset Drift Threshold:** `50.0%`
- **Reference Training Samples:** `36156`
- **Production Inference Samples:** `200`

### 🔬 Statistical Drift Tests (KS & Chi-Square)
| Feature | Type & Test | Status | p-value | Statistic | Reference | Production |
|---|---|---|---|---|---|---|
| `age` | numeric (Kolmogorov-Smirnov) | ⚠️ **DRIFT** | `0.0000` | `0.8167` | `40.91 (±10.60)` | `65.69 (±7.45)` |
| `balance` | numeric (Kolmogorov-Smirnov) | ⚠️ **DRIFT** | `0.0000` | `0.9351` | `1356.91 (±3003.81)` | `12800.55 (±3445.86)` |
| `day` | numeric (Kolmogorov-Smirnov) | ⚠️ **DRIFT** | `0.0000` | `0.7952` | `15.82 (±8.33)` | `27.43 (±2.28)` |
| `campaign` | numeric (Kolmogorov-Smirnov) | ⚠️ **DRIFT** | `0.0000` | `0.9041` | `2.76 (±3.09)` | `12.44 (±4.01)` |
| `pdays` | numeric (Kolmogorov-Smirnov) | ⚠️ **DRIFT** | `0.0000` | `0.8189` | `40.18 (±99.94)` | `45.52 (±22.70)` |
| `previous` | numeric (Kolmogorov-Smirnov) | ⚠️ **DRIFT** | `0.0000` | `0.9255` | `0.58 (±2.39)` | `6.90 (±2.58)` |
| `previously_contacted` | numeric (Kolmogorov-Smirnov) | ⚠️ **DRIFT** | `0.0000` | `0.8176` | `0.18 (±0.39)` | `1.00 (±0.00)` |
| `job` | categorical (Chi-Square) | ⚠️ **DRIFT** | `0.0000` | `1538.1786` | `top: blue-collar` | `top: retired` |
| `marital` | categorical (Chi-Square) | ⚠️ **DRIFT** | `0.0000` | `322.2104` | `top: married` | `top: divorced` |
| `education` | categorical (Chi-Square) | ⚠️ **DRIFT** | `0.0000` | `186.4891` | `top: secondary` | `top: tertiary` |
| `default` | categorical (Chi-Square) | ⚠️ **DRIFT** | `0.0000` | `371.4327` | `top: no` | `top: no` |
| `housing` | categorical (Chi-Square) | ⚠️ **DRIFT** | `0.0000` | `156.8159` | `top: yes` | `top: no` |
| `loan` | categorical (Chi-Square) | ⚠️ **DRIFT** | `0.0000` | `48.6633` | `top: no` | `top: no` |
| `contact` | categorical (Chi-Square) | ⚠️ **DRIFT** | `0.0000` | `1083.8535` | `top: cellular` | `top: telephone` |
| `month` | categorical (Chi-Square) | ⚠️ **DRIFT** | `0.0000` | `4489.9230` | `top: may` | `top: mar` |
| `poutcome` | categorical (Chi-Square) | ⚠️ **DRIFT** | `0.0000` | `2254.6484` | `top: unknown` | `top: success` |

---
### ⚙️ Action & Continuous Training Status
⚠️ **Continuous Training Required:** Production feature distributions have deviated significantly from the baseline training distribution. Triggering automatic pipeline reproduction (`dvc repro`) and quality gate evaluation.
