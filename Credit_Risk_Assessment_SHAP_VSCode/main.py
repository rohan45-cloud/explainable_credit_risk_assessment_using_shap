"""
Explainable Credit Risk Assessment Using SHAP
Run: python main.py

Downloads the UCI Default of Credit Card Clients dataset, trains three models,
evaluates them on one stratified hold-out test set, and generates SHAP plots.
"""

import os
import json
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np  # pyright: ignore[reportMissingModuleSource]
import pandas as pd  # pyright: ignore[reportMissingModuleSource]
import matplotlib.pyplot as plt
import seaborn as sns

from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split  # pyright: ignore[reportMissingModuleSource]
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve
)
from xgboost import XGBClassifier
import shap


RANDOM_STATE = 42
TEST_SIZE = 0.20
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


def load_dataset():
    print("\n[1/7] Downloading UCI dataset (internet connection required)...")
    dataset = fetch_ucirepo(id=350)
    X = dataset.data.features.copy()
    y_raw = dataset.data.targets.copy()

    if isinstance(y_raw, pd.DataFrame):
        if y_raw.shape[1] != 1:
            raise ValueError(f"Expected one target column, found: {list(y_raw.columns)}")
        y = y_raw.iloc[:, 0].copy()
    else:
        y = pd.Series(y_raw)

    # Remove record identifiers if present; IDs are not predictive features.
    id_cols = [
        c for c in X.columns
        if str(c).strip().lower() in {"id", "client_id", "customer_id"}
    ]
    if id_cols:
        print("Dropping identifier columns:", id_cols)
        X = X.drop(columns=id_cols)

    y = pd.to_numeric(y, errors="coerce")
    valid = y.notna()
    X = X.loc[valid].reset_index(drop=True)
    y = y.loc[valid].astype(int).reset_index(drop=True)

    if y.nunique() != 2:
        raise ValueError(f"Expected binary target; found classes {sorted(y.unique())}")

    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    print(f"Dataset loaded: {X.shape[0]} rows, {X.shape[1]} features")
    print("Target distribution:\n", y.value_counts().sort_index())
    return X, y


def train_and_evaluate(X, y):
    print("\n[2/7] Creating stratified train/test split...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    neg = int((y_train == 0).sum())
    pos = int((y_train == 1).sum())
    scale_pos_weight = neg / max(pos, 1)

    models = {
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=2000, class_weight="balanced",
                random_state=RANDOM_STATE
            ))
        ]),
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(
                n_estimators=300, min_samples_leaf=2,
                class_weight="balanced", random_state=RANDOM_STATE,
                n_jobs=-1
            ))
        ]),
        "XGBoost": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", XGBClassifier(
                n_estimators=350, max_depth=4, learning_rate=0.05,
                subsample=0.85, colsample_bytree=0.85,
                objective="binary:logistic", eval_metric="logloss",
                scale_pos_weight=scale_pos_weight,
                random_state=RANDOM_STATE, n_jobs=-1
            ))
        ])
    }

    print("\n[3/7] Training models and calculating test metrics...")
    fitted = {}
    predictions = {}
    probabilities = {}
    rows = []

    for name, model in models.items():
        print(f"  Training {name}...")
        model.fit(X_train, y_train)
        fitted[name] = model
        pred = model.predict(X_test)
        prob = model.predict_proba(X_test)[:, 1]
        predictions[name] = pred
        probabilities[name] = prob

        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1-score": f1_score(y_test, pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, prob)
        })

    results = pd.DataFrame(rows).sort_values(
        "ROC-AUC", ascending=False
    ).reset_index(drop=True)
    results.to_csv(OUTPUT_DIR / "model_comparison_metrics.csv", index=False)
    print("\nModel comparison (held-out test set):")
    print(results.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n[4/7] Creating classification reports and confusion matrices...")
    for name in models:
        print(f"\n--- {name} ---")
        print(classification_report(
            y_test, predictions[name],
            target_names=["No default (0)", "Default (1)"],
            zero_division=0
        ))
        cm = confusion_matrix(y_test, predictions[name])
        plt.figure(figsize=(5, 4))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Predicted 0", "Predicted 1"],
            yticklabels=["Actual 0", "Actual 1"]
        )
        plt.title(f"Confusion Matrix - {name}")
        plt.tight_layout()
        safe = name.lower().replace(" ", "_")
        plt.savefig(OUTPUT_DIR / f"confusion_matrix_{safe}.png", dpi=200)
        plt.close()

    print("\n[5/7] Creating ROC curve...")
    plt.figure(figsize=(7, 5))
    for name in models:
        fpr, tpr, _ = roc_curve(y_test, probabilities[name])
        auc = roc_auc_score(y_test, probabilities[name])
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "--", color="grey", label="Chance")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves - Credit Default Prediction")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "roc_curves.png", dpi=220)
    plt.close()

    print("\n[6/7] Generating SHAP explanations for XGBoost...")
    xgb_pipeline = fitted["XGBoost"]
    xgb_model = xgb_pipeline.named_steps["model"]
    imputer = xgb_pipeline.named_steps["imputer"]

    X_test_imp = pd.DataFrame(
        imputer.transform(X_test), columns=X_test.columns, index=X_test.index
    )
    sample_n = min(500, len(X_test_imp))
    X_shap = X_test_imp.sample(n=sample_n, random_state=RANDOM_STATE)

    explainer = shap.TreeExplainer(xgb_model)
    raw_shap = explainer.shap_values(X_shap)

    # Compatibility with SHAP versions that return a list or a 3-D array.
    if isinstance(raw_shap, list):
        shap_array = np.asarray(raw_shap[-1])
    else:
        shap_array = np.asarray(raw_shap)
        if shap_array.ndim == 3:
            shap_array = shap_array[:, :, -1]

    plt.figure()
    shap.summary_plot(shap_array, X_shap, show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "shap_summary_beeswarm.png", dpi=220, bbox_inches="tight")
    plt.close()

    importance = pd.DataFrame({
        "Feature": X_shap.columns,
        "Mean_Absolute_SHAP": np.abs(shap_array).mean(axis=0)
    }).sort_values("Mean_Absolute_SHAP", ascending=False)
    importance.to_csv(OUTPUT_DIR / "shap_global_feature_importance.csv", index=False)

    top = importance.head(15).sort_values("Mean_Absolute_SHAP")
    plt.figure(figsize=(8, 6))
    plt.barh(top["Feature"], top["Mean_Absolute_SHAP"])
    plt.xlabel("Mean absolute SHAP value")
    plt.title("Global SHAP Feature Importance - XGBoost")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "shap_global_importance_bar.png", dpi=220)
    plt.close()

    # Local waterfall for one sampled test record.
    local_i = 0
    expected = explainer.expected_value
    if isinstance(expected, (list, np.ndarray)):
        expected = np.asarray(expected).reshape(-1)[-1]
    local_exp = shap.Explanation(
        values=shap_array[local_i],
        base_values=float(expected),
        data=X_shap.iloc[local_i].values,
        feature_names=list(X_shap.columns)
    )
    shap.plots.waterfall(local_exp, max_display=15, show=False)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "shap_local_waterfall.png", dpi=220, bbox_inches="tight")
    plt.close()

    local_index = X_shap.index[local_i]
    local_probability = xgb_model.predict_proba(
        X_shap.iloc[[local_i]]
    )[0, 1]
    print(f"Local SHAP example: test row index={local_index}")
    print(f"XGBoost predicted default probability={local_probability:.4f}")
    print(f"Actual target={int(y_test.loc[local_index])}")

    print("\n[7/7] Saving experiment summary...")
    summary = {
        "dataset": "UCI Default of Credit Card Clients (dataset id 350)",
        "rows": int(len(X)),
        "features": int(X.shape[1]),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "positive_class": "Default (1)",
        "classification_threshold": 0.50,
        "xgboost_scale_pos_weight": float(scale_pos_weight),
        "best_model_by_test_roc_auc": str(results.iloc[0]["Model"]),
        "metrics": results.to_dict(orient="records"),
        "note": "Metrics belong to this specific hold-out experiment; they are not guaranteed future performance."
    }
    with open(OUTPUT_DIR / "experiment_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nDONE. All results saved in the 'outputs' folder.")
    print("Use the actual CSV metrics and generated plots in your IEEE paper.")
    print("\nResearch note: SHAP explains model behaviour; it does not prove causality or fairness.")


if __name__ == "__main__":
    try:
        X, y = load_dataset()
        train_and_evaluate(X, y)
    except Exception as exc:
        print("\nERROR:", str(exc))
        print(
            "\nCheck your internet connection and installed dependencies. "
            "If UCI is temporarily unavailable, try running the program again later."
        )
        raise
