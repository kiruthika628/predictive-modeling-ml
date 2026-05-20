# Predictive Modeling Using Machine Learning

A complete supervised-learning pipeline that trains and evaluates three classifiers
on the **Breast Cancer Wisconsin** dataset (569 samples, 30 features).

---

## Project Structure

```
ml_project/
├── main.py                  ← Run this to execute the full pipeline
├── data_preprocessing.py    ← Data loading, scaling, train/test split
├── model_training.py        ← Train Logistic Regression, Decision Tree, Random Forest
├── model_evaluation.py      ← Accuracy, Precision, Recall, F1, ROC AUC
├── visualization.py         ← Confusion matrices, ROC curves, feature importances
├── requirements.txt
│
├── data/                    ← Generated: raw CSV after first run
├── models/                  ← Generated: saved .pkl model files
└── outputs/                 ← Generated: all PNG plots
```

---

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full pipeline
python main.py
```

---

## What Each File Does

| File | Responsibility |
|------|---------------|
| `data_preprocessing.py` | Loads Breast Cancer dataset, StandardScaler normalization, 80/20 stratified split |
| `model_training.py` | GridSearchCV tuning for Logistic Regression, Decision Tree, Random Forest |
| `model_evaluation.py` | Computes Accuracy, Precision, Recall, F1, ROC AUC, Confusion Matrix |
| `visualization.py` | Saves 4 plots: confusion matrices, ROC curves, feature importances, bar comparison |

---

## Algorithms Used

### 1. Logistic Regression
- Linear model, strong baseline
- Tuned: `C` (regularization), `solver`

### 2. Decision Tree
- Interpretable, non-linear boundaries
- Tuned: `max_depth`, `min_samples_split`, `criterion`

### 3. Random Forest
- Ensemble of trees — typically best accuracy
- Tuned: `n_estimators`, `max_depth`, `min_samples_split`

---

## Output Plots

| File | Description |
|------|-------------|
| `outputs/confusion_matrices.png` | Side-by-side confusion matrices for all 3 models |
| `outputs/roc_curves.png` | ROC curves with AUC scores |
| `outputs/feature_importances.png` | Top 15 feature importances from Random Forest |
| `outputs/model_comparison.png` | Bar chart comparing Accuracy / Precision / Recall / F1 / AUC |

---

## Expected Results (approximate)

| Model | Accuracy | F1 | ROC AUC |
|-------|----------|----|---------|
| Logistic Regression | ~97% | ~0.97 | ~0.997 |
| Decision Tree | ~93% | ~0.93 | ~0.94  |
| Random Forest | ~97% | ~0.97 | ~0.998 |

---

## Dataset

**Breast Cancer Wisconsin (Diagnostic)**
- Source: `sklearn.datasets.load_breast_cancer()`
- Samples: 569 (212 malignant, 357 benign)
- Features: 30 numeric (radius, texture, perimeter, area, etc.)
- Task: Binary classification (0 = malignant, 1 = benign)