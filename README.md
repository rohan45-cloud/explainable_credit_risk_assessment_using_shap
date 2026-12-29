# Explainable Credit Risk Assessment Using SHAP

This project predicts whether a credit card customer is likely to default and uses SHAP to explain the model's prediction. It includes a Streamlit web app.

> Academic demo only. Not for real lending decisions.

## Features

- Logistic Regression, Random Forest and XGBoost comparison
- Stratified 80/20 split with 5-fold cross-validation on the training data
- Global and local SHAP explanations for XGBoost
- Gender and age subgroup analysis
- Web app to check a customer's risk score

## Dataset

[UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) (Taiwan, 2005): 30,000 customers, 23 features, about 22% defaults. It is downloaded automatically, so an internet connection is needed.

## Project structure

```
├── main.py            # training, evaluation, fairness and SHAP
├── app.py             # Streamlit web app
├── requirements.txt   # dependencies
└── outputs/           # created by main.py
```

## Setup (Windows, Python 3.12)

1. Open the project folder in VS Code (**File → Open Folder**).
2. Open a terminal (**Terminal → New Terminal**).
3. Create a virtual environment:

```bat
py -3.12 -m venv .venv
```

4. Activate it. In PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

In Command Prompt (also use this if PowerShell blocks activation):

```bat
.venv\Scripts\activate.bat
```

5. Install the libraries:

```bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install streamlit
```

## Run

Run the experiment first, then the web app:

```bat
python main.py
python -m streamlit run app.py
```

The first run needs an internet connection. The app opens at `http://localhost:8501`.

## Output files

`main.py` saves these in the `outputs` folder:

- `model_comparison_metrics.csv`
- `cross_validation_5fold_metrics.csv`
- `fairness_subgroup_metrics.csv`
- `fairness_group_gaps.csv`
- `experiment_summary.json`
- `confusion_matrix_*.png`
- `roc_curves.png`
- `shap_summary_beeswarm.png`
- `shap_global_feature_importance.csv`
- `shap_global_importance_bar.png`
- `shap_local_waterfall.png`

## Results (held-out test set)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | CV ROC-AUC |
|---|---|---|---|---|---|---|
| XGBoost | 0.765 | 0.475 | 0.623 | 0.539 | 0.777 | 0.781 |
| Random Forest | 0.794 | 0.535 | 0.530 | 0.532 | 0.768 | 0.778 |
| Logistic Regression | 0.680 | 0.367 | 0.620 | 0.461 | 0.708 | 0.727 |

## Limitations

- The data is old and from a single market.
- No hyperparameter tuning was done.
- Risk scores are not calibrated probabilities.
- Gender and age are used as model inputs.
- SHAP explains model behaviour, not real-world causes.
- Subgroup results are descriptive and do not certify fairness.

