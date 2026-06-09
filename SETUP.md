# Setup Guide

This guide will help you set up the **Fundraising Intelligence Platform for Animal Advocacy** on your machine.

## Prerequisites

- Python 3.9 or higher
- Git
- (Optional but recommended) Virtual environment tool (`venv`)

## Installation Steps

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/fundraising-intelligence-platform.git
cd fundraising-intelligence-platform
```

### 2. Create a Virtual Environment (Recommended)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

This installs:
- Streamlit (dashboard)
- CatBoost (ML model)
- pandas, scikit-learn, SHAP
- Plotly (visualizations)

### 4. Train the Model

The first time you run the project, you must train the donor propensity model:

```bash
python -m src.train_model
```

This will:
- Load sample data from `data/sample_donors.csv`
- Engineer features
- Train a CatBoost model
- Save the model to `models/catboost_donor_prediction.joblib`
- Save performance metrics

### 5. Run the Dashboard

```bash
streamlit run dashboard/app.py
```

The dashboard will open in your browser at `http://localhost:8501`.

## Project Configuration

Edit `config.yaml` to customize:
- Model parameters
- Data paths
- Dashboard title and behavior

## Sample Data

A realistic sample dataset is provided in `data/sample_donors.csv`. Use it to explore the tool before uploading your own donor data.

## Troubleshooting

**Common Issues:**

- **"Model not found"**: Run `python -m src.train_model` first
- **Missing packages**: Run `pip install -r requirements.txt` again
- **SHAP plot errors**: Make sure matplotlib is installed (`pip install matplotlib`)
- **Unicode errors on Windows**: The config file has been cleaned of special characters

**Need help?** Open an issue on GitHub or read [`docs/how_to_run.md`](docs/how_to_run.md).

---

**You're now ready to use AI to help animals.**

The next step is to upload your own (anonymized) donor data through the dashboard and start making smarter fundraising decisions.
