## How it works

**Business problem.** A health insurer wants to quote premiums that match each customer's risk. The model estimates the premium (₹) from age, body measurements and health history, and gives a range around the estimate.

**Data.** 986 customers of an Indian health insurer (*Medical Insurance Premium Prediction* dataset). No missing values and no duplicates.

### 1. Features
* Raw inputs: age, height, weight, diabetes, blood pressure problems, organ transplant, chronic disease, known allergies, family history of cancer, number of major surgeries.
* Engineered: **BMI**, **number of health conditions**, and a **health-risk score** with fixed weights from domain logic (transplant 3, chronic disease 2, family cancer history 2, other conditions 1, plus surgeries). The weights are not fitted on the premium, so the score cannot leak the target.

### 2. Model comparison and tuning
20% of customers are held back as a test set, stratified by age band. Linear regression, ridge, random forest, XGBoost and LightGBM are compared with **repeated 5-fold cross-validation** (3 repeats) on the remaining 80%. Ridge, random forest, XGBoost and LightGBM are tuned with **Optuna** (30 trials each, minimising CV RMSE). Random forest is the best single model.

### 3. Error analysis
Out-of-fold predictions of the best single model are grouped by age band and by number of conditions. Customers aged 25 and under have by far the largest percentage errors. About 90% of them pay exactly the base premium of ₹15,000, and a few pay much more. A model trained with squared error is pulled towards those few, so it over-prices most young customers.

### 4. Two customer segments
Customers aged 25 and under get their own model: gradient boosting with **absolute-error loss**, which predicts the median and is not pulled by outliers. Customers over 25 keep the tuned random forest. Several segment designs were compared with repeated cross-validation, and this one had the lowest MAPE and the most predictions within ±10%.

### 5. Prediction range
For each segment, the 90th percentile of out-of-fold absolute % errors gives the half-width of a 90% range (split-conformal style): premium × (1 ± q).

### 6. Explainability
The notebooks show SHAP values for the over-25 model. The app runs a what-if analysis: it changes one input at a time and shows how much the premium moves.

### Limitations
* Small dataset (986 customers) from one insurer. The test set has only 32 customers aged 25 or under, so segment-level test numbers are noisy.
* The dataset does not say whether premiums are annual, or what period they cover.
* Educational project, not an insurance quote.
