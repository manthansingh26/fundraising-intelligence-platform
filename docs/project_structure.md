# Project Structure

This document explains the purpose of each folder and key file in the **Fundraising Intelligence Platform for Animal Advocacy**.

## Directory Structure

```bash
fundraising-intelligence-platform/
├── src/                          # Core Python ML pipeline
│   ├── __init__.py              # Package initialization
│   ├── data_processing.py       # Load, clean, and split data
│   ├── feature_engineering.py   # Create behavioral features (recency, engagement, etc.)
│   ├── train_model.py           # Train CatBoost model + save metrics
│   ├── predict.py               # Make predictions on new donor data
│   └── explain.py               # SHAP explainability for individual predictions
│
├── dashboard/                    # User interface
│   └── app.py                   # Main Streamlit application (4 tabs)
│
├── data/                         # Datasets
│   └── sample_donors.csv        # Realistic synthetic donor data for demo
│
├── models/                       # Trained artifacts (gitignored by default)
│   ├── catboost_donor_prediction.joblib
│   ├── model_metrics.joblib
│   ├── feature_names.joblib
│   └── test_data.joblib
│
├── docs/                         # Documentation
│   ├── index.md
│   ├── project_structure.md     # This file
│   └── how_to_run.md
│
├── config.yaml                   # Central configuration (paths, ML params, etc.)
├── requirements.txt              # Python dependencies
├── README.md                     # Project overview and mission
├── CONTRIBUTING.md               # How to contribute
├── SETUP.md                      # Setup instructions
├── LICENSE                       # MIT License
└── .gitignore
```

## Key Design Decisions

- **Modular ML Pipeline**: Each step (load → engineer → train → predict → explain) is in its own file for maintainability.
- **Config-Driven**: All major settings live in `config.yaml`.
- **Explainability First**: SHAP integration is built-in because transparency is critical when working with nonprofits.
- **Non-technical Focus**: The Streamlit dashboard is designed for animal advocacy staff, not just data scientists.
- **Open Source Ready**: Comprehensive documentation, clear contribution guidelines, and MIT license.

This structure follows best practices from Cookiecutter Data Science while being tailored for the animal advocacy use case.

Last updated: June 2026
