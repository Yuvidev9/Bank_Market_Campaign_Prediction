# 🚨 **HIGH PRIORITY: PRODUCTION DATA DRIFT DETECTED**

### 📊 Monitoring Summary

- **Evaluation Timestamp:** `2026-12-03T10:38:41.700834+00:00`
- **Drifted Features:** **16 of 16** (100.0%)
- **Dataset Drift Threshold:** `20.0%`
- **Reference Training Samples:** `36156`
- **Production Inference Samples:** `229`

### 🔬 Statistical Drift Tests (KS & Chi-Square)

| Feature | Type & Test | Status | p-value | Statistic | Reference | Production |
|---|---|---|---|---|---|---|
| `age` | Numeric (Kolmogorov-Smirnov) | ⚠️ **DRIFT** | `0.0000` | `0.6957` | `Mean: 40.91, Std: 10.60` | `Mean: 61.66, Std: 12.70` |
| `balance` | Numeric (Kolmogorov-Smirnov) | ⚠️ **DRIFT** | `0.0000` | `0.9161` | `Mean: 1356.91, Std: 3003.85` | `Mean: 13890.00, Std: 9188.20` |
| `day` | Numeric (Kolmogorov-Smirnov) | ⚠️ **DRIFT** | `0.0000` | `0.6817` | `Mean: 15.82, Std: 8.33` | `Mean: 25.99, Std: 4.49` |
| `campaign` | Numeric (Kolmogorov-Smirnov) | ⚠️ **DRIFT** | `0.0000` | `0.7775` | `Mean: 2.76, Std: 3.09` | `Mean: 11.01, Std: 5.32` |
| `pdays` | Numeric (Kolmogorov-Smirnov) | ⚠️ **DRIFT** | `0.0000` | `0.7914` | `Mean: 40.18, Std: 99.94` | `Mean: 39.78, Std: 26.09` |
| `previous` | Numeric (Kolmogorov-Smirnov) | ⚠️ **DRIFT** | `0.0000` | `0.7989` | `Mean: 0.58, Std: 2.39` | `Mean: 6.03, Std: 3.33` |
| `previously_contacted` | Numeric (Kolmogorov-Smirnov) | ⚠️ **DRIFT** | `0.0000` | `0.7914` | `Mean: 0.18, Std: 0.39` | `Mean: 0.97, Std: 0.16` |
| `job` | Categorical (Chi-Square) | ⚠️ **DRIFT** | `0.0000` | `1326.8239` | `Unique: 12, Top: blue-collar` | `Unique: 6, Top: retired` |
| `marital` | Categorical (Chi-Square) | ⚠️ **DRIFT** | `0.0000` | `275.5041` | `Unique: 3, Top: married` | `Unique: 3, Top: divorced` |
| `education` | Categorical (Chi-Square) | ⚠️ **DRIFT** | `0.0000` | `229.3107` | `Unique: 4, Top: secondary` | `Unique: 3, Top: tertiary` |
| `default` | Categorical (Chi-Square) | ⚠️ **DRIFT** | `0.0000` | `350.0254` | `Unique: 2, Top: no` | `Unique: 2, Top: no` |
| `housing` | Categorical (Chi-Square) | ⚠️ **DRIFT** | `0.0000` | `191.6797` | `Unique: 2, Top: yes` | `Unique: 2, Top: no` |
| `loan` | Categorical (Chi-Square) | ⚠️ **DRIFT** | `0.0000` | `34.3867` | `Unique: 2, Top: no` | `Unique: 2, Top: no` |
| `contact` | Categorical (Chi-Square) | ⚠️ **DRIFT** | `0.0000` | `922.8961` | `Unique: 3, Top: cellular` | `Unique: 3, Top: telephone` |
| `month` | Categorical (Chi-Square) | ⚠️ **DRIFT** | `0.0000` | `4855.7765` | `Unique: 12, Top: may` | `Unique: 6, Top: mar` |
| `poutcome` | Categorical (Chi-Square) | ⚠️ **DRIFT** | `0.0000` | `1990.9392` | `Unique: 4, Top: unknown` | `Unique: 4, Top: success` |

---

### ⚙️ Action & Continuous Training Status

⚠️ **Continuous Training Required:** Production feature distributions have deviated significantly from the baseline training distribution. Triggering automatic pipeline reproduction (`dvc repro`) and quality gate evaluation.
