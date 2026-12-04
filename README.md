# Healthcare Premium Prediction: insurance premium regression

[![CI](https://github.com/fahimmuhammad/healthcare-premium-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/fahimmuhammad/healthcare-premium-prediction/actions/workflows/ci.yml)
[![Streamlit app](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://healthcare-premium-prediction-md-fahim-munshi.streamlit.app)

Regression model that estimates a customer's **health insurance premium (₹)** from age, body measurements and health history. **Error analysis** showed the model failing for young customers, which led to **separate models for two customer segments**. The project also has Optuna tuning, a 90% prediction range and a Streamlit app.

**Live app:** https://healthcare-premium-prediction-md-fahim-munshi.streamlit.app

![Streamlit app](reports/figures/app_screenshot.png)

## Results (hold-out test set: 198 customers, never used for training or tuning)

| Model | R² | MAE | MAPE | Within ±10% |
|---|---|---|---|---|
| **Final: two-segment model** | **0.872** | **₹980** | **3.6%** | **90.4%** |
| Best single model (tuned random forest) | 0.866 | ₹1,165 | 4.8% | 85.4% |

The 90% prediction range covered 88.9% of real premiums on the test set.

## The error analysis

Out-of-fold errors of the best single model, by age ([`reports/error_analysis_by_age.csv`](reports/error_analysis_by_age.csv)):

| Age | Customers | Mean abs. % error | Within ±10% |
|---|---|---|---|
| 18–25 | 128 | **11.5%** | **62%** |
| 26–30 | 81 | 8.4% | 77% |
| 31–40 | 154 | 4.3% | 89% |
| 41–50 | 189 | 4.5% | 89% |
| 51–66 | 236 | 2.2% | 96% |

**Why:** 90% of customers aged 25 or under pay exactly the base premium of ₹15,000, and a few pay much more. A squared-error model is pulled towards those few, so it over-prices most young customers.

**Fix:** customers aged ≤ 25 get a gradient-boosting model with **absolute-error loss** (it predicts the median, so outliers don't pull it). Everyone older keeps the tuned random forest. Options compared with repeated 5-fold CV ([`reports/segmentation_comparison.csv`](reports/segmentation_comparison.csv)):

| Model | CV MAPE | CV within ±10% | Young: MAPE | Young: within ±10% |
|---|---|---|---|---|
| **Segmented: median GBM (≤25) + random forest** | **3.9%** | **90.8%** | **4.4%** | **90.6%** |
| Segmented: median LightGBM (≤25) + random forest | 4.1% | 89.9% | 5.7% | 85.9% |
| Segmented: random forest + random forest | 5.0% | 86.4% | 12.0% | 62.5% |
| Single random forest | 5.2% | 85.5% | 11.5% | 61.7% |
| Segmented: linear (≤25) + random forest | 5.2% | 85.2% | 12.9% | 56.3% |

Just splitting the data is not enough: the gain comes from giving the young segment the right **loss function**.

![Error analysis](reports/figures/error_analysis.png)

## What the project does

| Step | Details |
|---|---|
| Data | 986 customers, 10 inputs, premium in ₹ ([data/README.md](data/README.md)) |
| Features | BMI, number of conditions, rule-based health-risk score (fixed weights, not fitted on the target) |
| Models | linear, ridge, random forest, XGBoost, LightGBM; median gradient boosting / LightGBM for the young segment |
| Tuning | Optuna TPE, 30 trials per model, repeated 5-fold CV RMSE ([`reports/optuna_trials.csv`](reports/optuna_trials.csv)) |
| Validation | 80/20 split stratified by age band; model choice only from CV on the 80% |
| Uncertainty | 90% range per segment from out-of-fold errors (split-conformal style) |
| Explainability | SHAP (notebook 3), what-if analysis in the app |
| Engineering | `src/` package, pytest (features, every model, segment routing, intervals, Streamlit `AppTest`), ruff, GitHub Actions CI |

![Actual vs predicted](reports/figures/actual_vs_predicted.png)

## Repository structure

```
├── streamlit_app.py              # Streamlit app
├── src/premium/
│   ├── features.py               # feature engineering, segment boundary
│   ├── models.py                 # candidate models, SegmentedRegressor, prediction intervals
│   ├── metrics.py                # R², RMSE, MAE, MAPE, ±10% share, error tables
│   └── train.py                  # full training run
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_error_analysis_and_segmentation.ipynb
│   └── 03_evaluation_and_explainability.ipynb
├── models/                       # premium_model.joblib, metadata.json
├── reports/                      # CSV reports and figures
├── docs/methodology.md
└── tests/
```

## Run it yourself

```bash
git clone https://github.com/fahimmuhammad/healthcare-premium-prediction.git
cd healthcare-premium-prediction
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
streamlit run streamlit_app.py
pytest -q
# retrain (put Medicalpremium.csv in data/raw/ first)
PYTHONPATH=src python -m premium.train --data data/raw/Medicalpremium.csv
```

## Limitations
* Small dataset from one insurer. Only 32 test customers are aged 25 or under, so segment-level test numbers are noisy.
* The dataset does not state the premium period.
* Educational project, not an insurance quote.

## Author
**Md Fahim Munshi** · [GitHub](https://github.com/fahimmuhammad) · [LinkedIn](https://www.linkedin.com/in/md-fahim-munshi)

Licence: MIT (code). The dataset is not included and belongs to its owners.
