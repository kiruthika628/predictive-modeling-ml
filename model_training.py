"""
model_training.py
-----------------
Trains three classifiers:
  1. Logistic Regression   (baseline linear model)
  2. Decision Tree         (interpretable tree-based)
  3. Random Forest         (ensemble, usually best accuracy)

Uses GridSearchCV for hyperparameter tuning on each model.
"""

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold


# -----------------------------------------------------------------
# Hyperparameter grids
# -----------------------------------------------------------------
PARAM_GRIDS = {
    "Logistic Regression": {
        "model": LogisticRegression(random_state=42, max_iter=1000),
        "params": {
            "C": [0.01, 0.1, 1, 10],
            "solver": ["lbfgs", "liblinear"],
        },
    },
    "Decision Tree": {
        "model": DecisionTreeClassifier(random_state=42),
        "params": {
            "max_depth": [3, 5, 7, None],
            "min_samples_split": [2, 5, 10],
            "criterion": ["gini", "entropy"],
        },
    },
    "Random Forest": {
        "model": RandomForestClassifier(random_state=42, n_jobs=-1),
        "params": {
            "n_estimators": [50, 100, 200],
            "max_depth": [3, 5, None],
            "min_samples_split": [2, 5],
        },
    },
}


def train_all_models(X_train, y_train, cv_folds=5):
    """
    Train all models with cross-validated hyperparameter search.

    Returns
    -------
    trained_models : dict  {name: best_estimator}
    """
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    trained_models = {}

    for name, config in PARAM_GRIDS.items():
        print(f"  → Training {name} ...")
        gs = GridSearchCV(
            config["model"],
            config["params"],
            cv=cv,
            scoring="accuracy",
            n_jobs=-1,
            verbose=0,
        )
        gs.fit(X_train, y_train)
        best = gs.best_estimator_
        trained_models[name] = best
        print(f"      Best params : {gs.best_params_}")
        print(f"      CV accuracy : {gs.best_score_:.4f}")

        # Persist model
        safe_name = name.lower().replace(" ", "_")
        joblib.dump(best, f"models/{safe_name}.pkl")

    return trained_models


if __name__ == "__main__":
    from data_preprocessing import load_and_preprocess
    X_train, X_test, y_train, y_test, _ = load_and_preprocess()
    models = train_all_models(X_train, y_train)
    print("\nSaved models:", list(models.keys()))