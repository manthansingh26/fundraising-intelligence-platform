import pandas as pd
import joblib
from pathlib import Path
from catboost import CatBoostClassifier
import shap
import yaml
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score, confusion_matrix
from src.data_processing import load_data, preprocess_data, split_data
from src.feature_engineering import create_features

def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)

def train_model():
    """Train CatBoost model for donor propensity prediction."""
    config = load_config()
    
    # Load and process data
    df = load_data("data/sample_donors.csv")
    df = create_features(df)
    
    X, y = preprocess_data(df, config)
    X_train, X_test, y_train, y_test = split_data(
        X, y, 
        test_size=config["ml"]["test_size"], 
        random_state=config["ml"]["random_state"]
    )
    
    # Train CatBoost model
    model = CatBoostClassifier(
        iterations=300,
        learning_rate=0.1,
        depth=6,
        random_seed=config["ml"]["random_state"],
        verbose=False,
        auto_class_weights="Balanced"
    )
    
    model.fit(X_train, y_train, eval_set=(X_test, y_test))
    
    # Calculate evaluation metrics
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_pred_proba)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist()
    }
    
    # Save model, metrics, and test data
    models_dir = Path(config["models"]["save_dir"])
    models_dir.mkdir(exist_ok=True)
    model_path = models_dir / config["models"]["default_model"]
    joblib.dump(model, model_path)
    joblib.dump(metrics, models_dir / "model_metrics.joblib")
    joblib.dump((X_test, y_test), models_dir / "test_data.joblib")
    
    # Save feature names
    joblib.dump(X.columns.tolist(), models_dir / "feature_names.joblib")
    
    print(f"Model trained and saved to {model_path}")
    print(f"Test Metrics - Accuracy: {metrics['accuracy']:.4f}, ROC-AUC: {metrics['roc_auc']:.4f}")
    
    return model, X_test, metrics

if __name__ == "__main__":
    train_model()