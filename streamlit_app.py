"""Streamlit app: estimate a health insurance premium."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from premium.features import bmi_category, build_features  # noqa: E402

st.set_page_config(page_title="Healthcare Premium Prediction", page_icon="🩺", layout="wide")


@st.cache_resource
def load():
    model = joblib.load(ROOT / "models" / "premium_model.joblib")
    meta = json.loads((ROOT / "models" / "metadata.json").read_text())
    return model, meta


@st.cache_data
def report(name: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / "reports" / name)


model, meta = load()


def predict(row: dict) -> tuple[float, str]:
    X = build_features(pd.DataFrame([row]))
    pred = float(model.predict(X)[0])
    seg = model.segment(X)[0] if hasattr(model, "segment") else "all"
    return pred, seg


def inr(x: float) -> str:
    return f"₹{x:,.0f}"


with st.sidebar:
    st.title("🩺 Healthcare Premium Prediction")
    st.caption("Health insurance premium regression with segment-specific models")
    t = meta["test"]
    st.markdown("**Final model**")
    st.markdown(
        "Two segments: **age ≤ 25** → gradient boosting with absolute-error loss (median); "
        f"**over 25** → tuned {meta['best_single_model'].replace('_', ' ')}"
    )
    st.markdown("**Hold-out test set**")
    st.markdown(
        f"R² **{t['r2']:.3f}** · MAE {inr(t['mae'])} · MAPE {t['mape_pct']:.1f}%  \n"
        f"**{t['within_10pct']:.0%}** of premiums predicted within ±10%"
    )
    st.markdown("[Source code on GitHub](https://github.com/fahimmuhammad/healthcare-premium-prediction)")
    st.caption("Educational project. Not an insurance quote.")

tab_quote, tab_perf, tab_err, tab_method = st.tabs(
    ["Estimate a premium", "Model performance", "Error analysis", "How it works"]
)

with tab_quote:
    st.subheader("Customer profile")
    c1, c2, c3 = st.columns(3)
    with c1:
        age = st.slider("Age", 18, 66, 30)
        height = st.slider("Height (cm)", 145, 190, 168)
        weight = st.slider("Weight (kg)", 50, 135, 72)
        bmi = weight / (height / 100) ** 2
        st.caption(f"BMI **{bmi:.1f}** ({bmi_category(bmi)})")
    with c2:
        diabetes = st.toggle("Diabetes")
        bp = st.toggle("Blood pressure problems")
        chronic = st.toggle("Chronic disease")
        allergies = st.toggle("Known allergies")
    with c3:
        transplant = st.toggle("Had an organ transplant")
        cancer = st.toggle("Family history of cancer")
        surgeries = st.select_slider("Major surgeries", options=[0, 1, 2, 3], value=0)

    row = {
        "Age": age,
        "Diabetes": int(diabetes),
        "BloodPressureProblems": int(bp),
        "AnyTransplants": int(transplant),
        "AnyChronicDiseases": int(chronic),
        "Height": height,
        "Weight": weight,
        "KnownAllergies": int(allergies),
        "HistoryOfCancerInFamily": int(cancer),
        "NumberOfMajorSurgeries": surgeries,
    }
    pred, seg = predict(row)
    q = meta["interval_q90"].get(seg, max(meta["interval_q90"].values()))

    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("Estimated premium", inr(pred))
    m2.metric("90% range", f"{inr(pred * (1 - q))} – {inr(pred * (1 + q))}")
    m3.metric("Model used", "Young customers (≤25)" if seg == "young" else "Customers over 25")
    st.caption(
        f"The range covered {meta['interval_test_coverage']:.0%} of real premiums on the hold-out test set."
    )

    st.markdown("#### What changes the premium? (what-if analysis)")
    effects = []
    for col, label in [
        ("AnyTransplants", "Organ transplant"),
        ("AnyChronicDiseases", "Chronic disease"),
        ("HistoryOfCancerInFamily", "Family history of cancer"),
        ("BloodPressureProblems", "Blood pressure problems"),
        ("Diabetes", "Diabetes"),
        ("KnownAllergies", "Known allergies"),
    ]:
        flipped = dict(row, **{col: 1 - row[col]})
        p2, _ = predict(flipped)
        delta = (pred - p2) if row[col] == 1 else (p2 - pred)
        effects.append({"factor": label, "effect": delta, "has_it": bool(row[col])})
    for label, change in [("10 years older", 10), ("10 kg heavier", 0)]:
        alt = dict(row)
        if change:
            alt["Age"] = min(66, age + 10)
        else:
            alt["Weight"] = weight + 10
        p2, _ = predict(alt)
        effects.append({"factor": label, "effect": p2 - pred, "has_it": False})
    eff = pd.DataFrame(effects).sort_values("effect")
    fig = go.Figure(
        go.Bar(
            x=eff["effect"],
            y=[
                f"{f} {'(you have it)' if h else ''}"
                for f, h in zip(eff["factor"], eff["has_it"], strict=True)
            ],
            orientation="h",
            marker_color=["#c0392b" if v > 0 else "#1e8449" for v in eff["effect"]],
            text=[f"{'+' if v >= 0 else '−'}{inr(abs(v))}" for v in eff["effect"]],
            textposition="outside",
        )
    )
    fig.update_layout(
        height=380,
        margin=dict(l=10, r=40, t=10, b=10),
        xaxis_title="Change in predicted premium (₹) if this factor is present / changes",
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Each bar re-runs the model with one input changed and everything else kept the same.")

with tab_perf:
    st.subheader("Hold-out test set (20%, never used for training or tuning)")
    rows = [
        {"model": "Final: two-segment model", **meta["test"]},
        {"model": f"Single {meta['best_single_model']}", **meta["test_single_model"]},
        {"model": "Final model, young customers only", **meta["test_young"]},
        {"model": "Final model, customers over 25", **meta["test_rest"]},
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption(
        "R² inside the young segment is not meaningful: most young customers pay the same base premium, "
        "so the segment has almost no variance to explain. MAPE and the ±10% share are the useful measures there."
    )
    tp = report("test_predictions.csv")
    tp["segment"] = (tp["Age"] <= meta["young_max_age"]).map({True: "Age ≤ 25", False: "Age > 25"})
    fig = px.scatter(tp, x="actual", y="predicted", color="segment", opacity=0.75, height=450)
    lo, hi = tp[["actual", "predicted"]].min().min(), tp[["actual", "predicted"]].max().max()
    fig.add_shape(type="line", x0=lo, y0=lo, x1=hi, y1=hi, line=dict(dash="dash", color="grey"))
    fig.update_layout(xaxis_title="Actual premium (₹)", yaxis_title="Predicted premium (₹)")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Single models (repeated 5-fold CV on the training set, Optuna-tuned)")
    st.dataframe(report("single_model_cv.csv"), hide_index=True, use_container_width=True)

with tab_err:
    st.subheader("Where does the best single model go wrong?")
    by_age = report("error_analysis_by_age.csv")
    fig = px.bar(by_age, x="group", y="mape_pct", text="mape_pct", height=360)
    fig.update_layout(xaxis_title="Age band", yaxis_title="Mean absolute % error")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(by_age, hide_index=True, use_container_width=True)
    st.markdown(
        f"""
Errors are much larger for customers aged 25 and under. **{meta["young_base_premium_share"]:.0%}** of them
pay exactly the base premium of {inr(meta["base_premium"])}; a few pay far more. A model trained with
squared error on everyone is pulled up by those few, so it over-prices most young customers.

**Fix:** a separate model for the young segment trained with **absolute-error loss** (it predicts the median,
so outliers do not pull it), and the tuned model for everyone else.
"""
    )
    st.subheader("Segmentation options (repeated 5-fold CV)")
    st.dataframe(report("segmentation_comparison.csv"), hide_index=True, use_container_width=True)

with tab_method:
    st.markdown((ROOT / "docs" / "methodology.md").read_text())
