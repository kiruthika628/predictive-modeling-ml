"""
data_preprocessing.py
---------------------
Loads the Breast Cancer dataset and prepares it for ML training.
Handles: loading, train/test split, feature scaling.
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_and_preprocess(test_size=0.2, random_state=42):
    """
    Load the Breast Cancer dataset, scale features, and split into
    train / test sets.

    Returns
    -------
    X_train, X_test : np.ndarray  (scaled)
    y_train, y_test : np.ndarray  (0 = malignant, 1 = benign)
    feature_names   : list[str]
    """
    # --- Load Dataset ---
    data = load_breast_cancer()
    X = data.data          # shape (569, 30)
    y = data.target        # 0 = malignant, 1 = benign
    feature_names = list(data.feature_names)

    # --- Save raw data as CSV for reference ---
    df = pd.DataFrame(X, columns=feature_names)
    df["target"] = y
    df["diagnosis"] = df["target"].map({0: "malignant", 1: "benign"})
    import os; os.makedirs("data", exist_ok=True)
    df.to_csv("data/breast_cancer_raw.csv", index=False)

    # --- Train / Test Split ---
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # --- Feature Scaling ---
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    # Save scaler for reuse
    import joblib
    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler, "models/scaler.pkl")

    return X_train, X_test, y_train, y_test, feature_names


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, features = load_and_preprocess()
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"Class balance (train) — 0: {(y_train==0).sum()}, 1: {(y_train==1).sum()}")
    print("Raw data saved to data/breast_cancer_raw.csv")