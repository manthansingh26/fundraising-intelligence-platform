import pandas as pd
import joblib
from pathlib import Path
import shap
from src.feature_engineering import create_features

def load_model():
    model_path = Path("models/catboost_donor_prediction.joblib")
    if not model_path.exists():
        raise FileNotFoundError("Model not found. Please train the model first using src/train_model.py")
    return joblib.load(model_path)

def load_feature_names():
    feature_path = Path("models/feature_names.joblib")
    if feature_path.exists():
        return joblib.load(feature_path)
    return None

def predict_donor_probabilities(input_data: pd.DataFrame):
    """
    Predict probability that a donor will give again.
    Returns DataFrame with predictions and SHAP explanations.
    """
    model = load_model()
    feature_names = load_feature_names()
    
    # Keep original donor_id for reference
    donor_ids = None
    if "donor_id" in input_data.columns:
        donor_ids = input_data["donor_id"].copy()
        input_data = input_data.drop(columns=["donor_id"])
    
    # Ensure all engineered features are present
    processed = create_features(input_data)
    
    # Make prediction
    probabilities = model.predict_proba(processed)[:, 1]
    predictions = model.predict(processed)
    
    result = processed.copy()
    result["donation_probability"] = probabilities.round(4)
    result["predicted_to_donate"] = predictions.astype(bool)
    
    if donor_ids is not None:
        result = pd.concat([pd.DataFrame({"donor_id": donor_ids}), result], axis=1)
    
    return result, model, processed

if __name__ == "__main__":
    # Demo prediction
    df = pd.read_csv("data/sample_donors.csv")
    results, model, X = predict_donor_probabilities(df)
    print(results[["donation_probability", "predicted_to_donate"]])