from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from main import OUTPUT_DIR, RANDOM_STATE, TEST_SIZE, load_dataset

st.set_page_config(page_title="Explainable Credit Risk", layout="wide")

months = ["Sep", "Aug", "Jul", "Jun", "May", "Apr"]
LABELS = (  # same order as dataset columns X1 to X23
    ["Credit limit (NT$)", "Sex (1=male, 2=female)",
     "Education (1=grad, 2=university, 3=high school, 4=other)",
     "Marriage (1=married, 2=single, 3=other)", "Age"]
    + [f"Repayment status {m}" for m in months]
    + [f"Bill amount {m}" for m in months]
    + [f"Amount paid {m}" for m in months]
)


@st.cache_resource(show_spinner="Training the model (first run only)...")
def load_model():
    X, y = load_dataset()
    X_train, X_test, y_train, _ = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    # Keep these settings identical to the XGBoost pipeline in main.py
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", XGBClassifier(
            n_estimators=350, max_depth=4, learning_rate=0.05,
            subsample=0.85, colsample_bytree=0.85,
            objective="binary:logistic", eval_metric="logloss",
            scale_pos_weight=(y_train == 0).sum() / max((y_train == 1).sum(), 1),
            random_state=RANDOM_STATE, n_jobs=-1,
        )),
    ])
    model.fit(X_train, y_train)
    return model, shap.TreeExplainer(model.named_steps["model"]), X_test


model, explainer, X_test = load_model()

st.title("Explainable credit risk assessment")
st.caption("Academic demo. Not for real lending decisions.")

predict_tab, results_tab, fairness_tab = st.tabs(
    ["Check a customer", "Model results", "Fairness"]
)

with predict_tab:
    ids = list(X_test.index)
    row = st.selectbox(
        "Start from test customer", ids,
        index=ids.index(20639) if 20639 in ids else 0,
    )
    with st.form("customer"):
        cols = st.columns(3)
        values = []
        for i, (column, label) in enumerate(zip(X_test.columns, LABELS)):
            values.append(cols[i % 3].number_input(
                label, value=int(X_test.loc[row, column]), step=1, key=f"{row}_{i}"
            ))
        st.form_submit_button("Check risk")

    customer = pd.DataFrame([values], columns=X_test.columns)
    score = float(model.predict_proba(customer)[0, 1])
    st.subheader(f"Default risk score: {score:.4f}")
    st.write("Predicted: default" if score >= 0.5 else "Predicted: no default")
    st.caption("Class-weighted model, so this score is not a calibrated probability.")

    st.subheader("Why the model gave this score")
    st.write("Red bars pushed the score up and blue bars pushed it down.")
    imputed = model.named_steps["imputer"].transform(customer)
    explanation = explainer(pd.DataFrame(imputed, columns=X_test.columns))[0]
    explanation.feature_names = LABELS
    shap.plots.waterfall(explanation, max_display=12, show=False)
    st.pyplot(plt.gcf(), clear_figure=True)


def show(filename):
    path = Path(OUTPUT_DIR) / filename
    if not path.exists():
        st.info(f"{filename} not found. Run python main.py first.")
    elif path.suffix == ".csv":
        st.dataframe(pd.read_csv(path), hide_index=True)
    else:
        st.image(str(path))


with results_tab:
    st.subheader("Held-out test set")
    show("model_comparison_metrics.csv")
    st.subheader("5-fold cross-validation")
    show("cross_validation_5fold_metrics.csv")
    show("roc_curves.png")
    st.subheader("Global SHAP importance (features X1 to X23)")
    show("shap_summary_beeswarm.png")

with fairness_tab:
    st.write("Descriptive subgroup results, not a legal fairness certification.")
    show("fairness_group_gaps.csv")
    show("fairness_subgroup_metrics.csv")