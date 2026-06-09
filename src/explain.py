import shap
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import streamlit as st
from src.predict import load_model, load_feature_names, predict_donor_probabilities

def get_shap_explainer(model, X_background):
    """Create SHAP explainer for CatBoost model."""
    return shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")

def explain_prediction(model, processed_row: pd.DataFrame, feature_names=None):
    """
    Generate SHAP explanation for a single prediction.
    Returns SHAP values and a matplotlib figure.
    """
    if feature_names is None:
        feature_names = load_feature_names()
    
    explainer = get_shap_explainer(model, processed_row)
    shap_values = explainer.shap_values(processed_row)
    
    # For binary classification, shap_values is a list
    if isinstance(shap_values, list):
        shap_values = shap_values[1]  # Positive class
    
    return shap_values, explainer

def plot_shap_waterfall(shap_values, feature_names, expected_value, max_display=10):
    """Create SHAP waterfall plot for Streamlit."""
    fig = plt.figure(figsize=(10, 6))
    shap.waterfall_plot(
        shap.Explanation(
            values=shap_values[0],
            base_values=expected_value,
            data=feature_names,
            feature_names=feature_names
        ),
        max_display=max_display
    )
    plt.tight_layout()
    return fig

def explain_single_donor(donor_data: pd.DataFrame, donor_index: int = 0):
    """Explain a specific donor's prediction."""
    model = load_model()
    results, model, processed = predict_donor_probabilities(donor_data)
    
    # Get the specific row
    row = processed.iloc[[donor_index]]
    feature_names = processed.columns.tolist()
    
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(row)
        
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        
        expected_value = explainer.expected_value
        if isinstance(expected_value, list):
            expected_value = expected_value[1]
            
        return {
            "shap_values": shap_values,
            "expected_value": float(expected_value),
            "feature_names": feature_names,
            "probability": float(results.iloc[donor_index]["donation_probability"]),
            "row_data": row.iloc[0].to_dict()
        }
    except Exception as e:
        st.error(f"SHAP explanation error: {str(e)}")
        return None