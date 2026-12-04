"""Generate the analysis notebooks (then run them with nbconvert --execute)."""

from pathlib import Path

import nbformat as nbf

OUT = Path(__file__).resolve().parents[1] / "notebooks"
OUT.mkdir(exist_ok=True)

SETUP = """import sys, json, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path.cwd().parent
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
sns.set_theme(style="whitegrid")
from premium.features import *
raw = pd.read_csv(ROOT / "data" / "raw" / "Medicalpremium.csv")
X = build_features(raw); y = raw[TARGET]
print(raw.shape)"""


def nb(cells):
    book = nbf.v4.new_notebook()
    book["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    book["cells"] = [
        nbf.v4.new_markdown_cell(c[3:]) if c.startswith("md:") else nbf.v4.new_code_cell(c) for c in cells
    ]
    return book


eda = nb(
    [
        "md:# 1. Exploratory data analysis\n\n986 customers of a health insurer in India: age, height, weight, five health conditions, "
        "family history of cancer, number of major surgeries, and the premium (₹). Goal: predict the premium.",
        SETUP,
        "raw.describe().T",
        "print('Missing values:', int(raw.isna().sum().sum()), '| duplicates:', int(raw.duplicated().sum()))\n"
        "print(y.value_counts().head(8))",
        "md:The premium takes only a few dozen distinct values: insurers price in bands, and ₹15,000 is the base price.",
        "fig, ax = plt.subplots(1, 2, figsize=(14, 4))\n"
        "sns.histplot(y, bins=30, ax=ax[0], color='#2e86c1'); ax[0].set_title('Premium distribution')\n"
        "sns.scatterplot(x=raw.Age, y=y, alpha=.5, ax=ax[1], color='#2e86c1'); ax[1].set_title('Premium vs age')\n"
        "plt.tight_layout(); plt.savefig(ROOT/'reports/figures/premium_vs_age.png', dpi=120)",
        "md:Age is the main driver, and the price steps up around 25, 30 and 50. Almost every customer aged 25 or younger "
        "pays the base premium.",
        "cols = ['Diabetes','BloodPressureProblems','AnyTransplants','AnyChronicDiseases','KnownAllergies','HistoryOfCancerInFamily','NumberOfMajorSurgeries']\n"
        "fig, ax = plt.subplots(2, 4, figsize=(18, 8))\n"
        "for a, c in zip(ax.ravel(), cols):\n"
        "    sns.boxplot(x=raw[c], y=y, ax=a, color='#aed6f1'); a.set_title(c)\n"
        "sns.boxplot(x=X['BMI'].apply(bmi_category), y=y, ax=ax[1,3], order=['Underweight','Normal','Overweight','Obese'], color='#aed6f1'); ax[1,3].set_title('BMI category')\n"
        "plt.tight_layout(); plt.savefig(ROOT/'reports/figures/premium_by_condition.png', dpi=120)",
        "md:Organ transplants, chronic disease and family history of cancer raise the premium most. "
        "Diabetes and blood pressure problems raise the median by about ₹2,000; known allergies make almost no difference.",
        "plt.figure(figsize=(11, 9))\n"
        "sns.heatmap(pd.concat([X, y], axis=1).corr(), annot=True, fmt='.2f', cmap='RdBu_r', center=0)\n"
        "plt.title('Correlation'); plt.tight_layout(); plt.savefig(ROOT/'reports/figures/correlation.png', dpi=120)",
    ]
)

err = nb(
    [
        "md:# 2. Error analysis and customer segmentation\n\n"
        "Out-of-fold predictions of the best tuned single model (5-fold CV on the training set) show where the model fails.",
        SETUP,
        "meta = json.loads((ROOT/'models/metadata.json').read_text())\n"
        "oof = pd.read_csv(ROOT/'reports/oof_predictions_single.csv')\n"
        "oof['error_pct'] = (oof.predicted - oof.actual) / oof.actual * 100\n"
        "print('Best single model:', meta['best_single_model'])\n"
        "pd.read_csv(ROOT/'reports/error_analysis_by_age.csv')",
        "fig, ax = plt.subplots(1, 2, figsize=(15, 4.5))\n"
        "sns.scatterplot(data=oof, x='Age', y='error_pct', alpha=.5, ax=ax[0], color='#c0392b'); ax[0].axhline(10, ls='--', c='k'); ax[0].axhline(-10, ls='--', c='k'); ax[0].axvline(25.5, c='#2e86c1')\n"
        "ax[0].set_title('Out-of-fold error % by age (dashed = ±10%)')\n"
        "sns.histplot(oof.assign(seg=np.where(oof.Age<=25,'Age ≤ 25','Age > 25')), x='error_pct', hue='seg', bins=40, ax=ax[1], element='step')\n"
        "ax[1].set_title('Error % distribution by segment')\n"
        "plt.tight_layout(); plt.savefig(ROOT/'reports/figures/error_analysis.png', dpi=120)",
        "young = oof[oof.Age <= 25]\n"
        'print(f"Young customers: {len(young)}, paying the base premium: {(young.actual == young.actual.min()).mean():.1%}")\n'
        'print(f"Mean predicted premium for young customers who pay the base price: {young[young.actual == young.actual.min()].predicted.mean():,.0f}")',
        "md:**Finding.** The model over-prices most young customers. Nearly all of them pay the base premium, but a few "
        "pay much more (and the data does not fully explain why). A model trained with squared error is pulled towards "
        "those few, so it predicts too much for everyone else in that age group.\n\n"
        "**Fix.** Train a separate model for customers aged 25 and under with *absolute-error* loss, which predicts the "
        "median and ignores the pull of outliers. Everyone else keeps the tuned model. The table compares the options "
        "with repeated 5-fold cross-validation:",
        "pd.read_csv(ROOT/'reports/segmentation_comparison.csv')",
        "md:The segmented model with a median model for the young segment gives the lowest MAPE and the highest share of "
        "predictions within ±10%. R² barely moves, because R² is dominated by the large premiums of older customers.",
        "pd.read_csv(ROOT/'reports/error_analysis_by_conditions.csv')",
    ]
)

ev = nb(
    [
        "md:# 3. Final evaluation and explainability",
        SETUP,
        "import joblib, shap\nmeta = json.loads((ROOT/'models/metadata.json').read_text())\nmodel = joblib.load(ROOT/'models/premium_model.joblib')\n"
        "print(meta['final_model'])\n"
        "pd.DataFrame({'final (test)': meta['test'], f\"single {meta['best_single_model']} (test)\": meta['test_single_model'], "
        "'final, age ≤ 25': meta['test_young'], 'final, age > 25': meta['test_rest']})",
        "tp = pd.read_csv(ROOT/'reports/test_predictions.csv')\n"
        "fig, ax = plt.subplots(1, 2, figsize=(14, 5))\n"
        "for a, col, title in [(ax[0], 'predicted_single', 'Single model'), (ax[1], 'predicted', 'Final two-segment model')]:\n"
        "    sns.scatterplot(x=tp.actual, y=tp[col], hue=np.where(tp.Age<=25,'Age ≤ 25','Age > 25'), ax=a, alpha=.7)\n"
        "    a.plot([15000, 40000], [15000, 40000], 'k--'); a.set_title(f'{title}: test set'); a.set_xlabel('actual'); a.set_ylabel('predicted')\n"
        "plt.tight_layout(); plt.savefig(ROOT/'reports/figures/actual_vs_predicted.png', dpi=120)",
        "md:## Prediction intervals\nThe 90% range is built from out-of-fold errors per segment (split-conformal style).",
        "print('Relative half-width per segment:', {k: round(v, 3) for k, v in meta['interval_q90'].items()})\n"
        "print('Coverage on the test set:', meta['interval_test_coverage'])",
        "md:## SHAP: what drives premiums for customers over 25",
        "rest = model.rest_model_ if hasattr(model, 'rest_model_') else model\n"
        "Xr = X[X.Age > 25]\n"
        "sv = shap.TreeExplainer(rest).shap_values(Xr)\n"
        "shap.summary_plot(sv, Xr, show=False); plt.tight_layout(); plt.savefig(ROOT/'reports/figures/shap_summary.png', dpi=120)",
    ]
)

for name, book in [
    ("01_eda.ipynb", eda),
    ("02_error_analysis_and_segmentation.ipynb", err),
    ("03_evaluation_and_explainability.ipynb", ev),
]:
    nbf.write(book, OUT / name)
    print("wrote", name)
