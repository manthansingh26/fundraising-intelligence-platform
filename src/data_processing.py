"""
Data processing module for the Fundraising Intelligence Platform.

Handles loading donor data, preprocessing, and train/test splitting.
Designed specifically for animal advocacy donor propensity modeling.
"""
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
import yaml


def load_config() -> dict:
    """Load configuration from config.yaml."""
    with open("config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_data(file_path: str = "data/sample_donors.csv") -> pd.DataFrame:
    """Load donor data from CSV file.
    
    Args:
        file_path: Path to the CSV file containing donor information.
        
    Returns:
        pandas DataFrame with raw donor data.
    """
    df = pd.read_csv(file_path)
    return df


def preprocess_data(df: pd.DataFrame, config: dict = None) -> tuple:
    """Preprocess donor data for modeling.
    
    - Drops donor_id column (if present)
    - Handles missing values using median imputation
    - Separates features (X) from target variable (y)
    
    Args:
        df: Input DataFrame
        config: Configuration dictionary (loaded automatically if None)
        
    Returns:
        Tuple of (X, y) where X contains features and y is the target.
    """
    if config is None:
        config = load_config()
    
    target = config["ml"]["target_column"]
    
    # Drop identifier column if it exists
    if "donor_id" in df.columns:
        df = df.drop(columns=["donor_id"])
    
    # Impute missing values for numeric columns
    numeric_cols = df.select_dtypes(include=["number"]).columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
    
    X = df.drop(columns=[target])
    y = df[target]
    
    return X, y


def split_data(X, y, test_size: float = 0.2, random_state: int = 42):
    """Split data into training and test sets with stratification.
    
    Args:
        X: Feature matrix
        y: Target vector
        test_size: Proportion of dataset to include in test split
        random_state: Random seed for reproducibility
        
    Returns:
        X_train, X_test, y_train, y_test
    """
    return train_test_split(
        X, y, 
        test_size=test_size, 
        random_state=random_state, 
        stratify=y,
        shuffle=True
    )
