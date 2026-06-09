"""
Feature engineering module for donor propensity modeling.

Creates behavioral and demographic features that help predict 
whether a donor will give again. Features are tailored for 
animal advocacy organizations.
"""
import pandas as pd


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer features that capture donor behavior and engagement.
    
    Key features created:
    - recency_score: How recent was the last donation (normalized)
    - cause_engagement: Combined interest and engagement score
    - income_level: Normalized income bracket (0-3)
    - donation_frequency: Donations per unit time
    
    Args:
        df: Raw donor DataFrame
        
    Returns:
        DataFrame with additional engineered features.
    """
    df = df.copy()
    
    # Recency features
    if "last_donation_days_ago" in df.columns:
        df["recency_score"] = 1 / (1 + df["last_donation_days_ago"] / 30.0)
        df["is_recent_donor"] = (df["last_donation_days_ago"] < 90).astype(int)
    
    # Donation history features
    if all(col in df.columns for col in ["previous_donations", "total_donated"]):
        df["avg_donation"] = df["total_donated"] / (df["previous_donations"] + 1)
        df["donation_frequency"] = df["previous_donations"] / (df.get("last_donation_days_ago", 365) + 1)
    
    # Cause alignment
    if all(col in df.columns for col in ["animal_cause_interest", "engagement_score"]):
        df["cause_engagement"] = (
            df["animal_cause_interest"] * df["engagement_score"]
        )
    
    # Income level (ordinal)
    if "income" in df.columns:
        df["income_level"] = pd.qcut(
            df["income"], q=4, labels=[0, 1, 2, 3]
        ).astype(int)
    
    return df
