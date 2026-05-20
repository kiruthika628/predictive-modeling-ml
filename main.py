"""
Predictive Modeling Using Machine Learning
==========================================
Main pipeline: Load data → Preprocess → Train → Evaluate → Visualize
"""

import os
import warnings
warnings.filterwarnings("ignore")

from data_preprocessing import load_and_preprocess
from model_training import train_all_models
from model_evaluation import evaluate_models, print_summary
from visualization import plot_all

def main():
    print("=" * 60)
    print("  PREDICTIVE MODELING USING MACHINE LEARNING")
    print("=" * 60)

    # Step 1: Load and Preprocess Data
    print("\n[1/4] Loading and preprocessing data...")
    X_train, X_test, y_train, y_test, feature_names = load_and_preprocess()
    print(f"  Train samples: {X_train.shape[0]}, Test samples: {X_test.shape[0]}")
    print(f"  Features: {X_train.shape[1]}")

    # Step 2: Train Models
    print("\n[2/4] Training models...")
    trained_models = train_all_models(X_train, y_train)
    print(f"  Trained {len(trained_models)} models: {list(trained_models.keys())}")

    # Step 3: Evaluate Models
    print("\n[3/4] Evaluating models...")
    results = evaluate_models(trained_models, X_test, y_test)
    print_summary(results)

    # Step 4: Visualize Results
    print("\n[4/4] Generating visualizations...")
    os.makedirs("outputs", exist_ok=True)
    plot_all(trained_models, results, X_test, y_test, feature_names)
    print("  Saved plots to outputs/")

    print("\n✅ Project complete! Check the outputs/ folder for all plots.\n")

if __name__ == "__main__":
    main()