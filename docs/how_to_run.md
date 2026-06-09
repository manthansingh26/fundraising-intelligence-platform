# How to Run the Platform

This guide provides step-by-step instructions for running the **Fundraising Intelligence Platform for Animal Advocacy**.

## Quick Start (Recommended)

```bash
# 1. Clone and enter directory
git clone https://github.com/YOUR_USERNAME/fundraising-intelligence-platform.git
cd fundraising-intelligence-platform

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train the model
python -m src.train_model

# 4. Launch the dashboard
streamlit run dashboard/app.py
```

## Detailed Step-by-Step

### Step 1: Environment Setup
Follow the instructions in [`SETUP.md`](../SETUP.md).

### Step 2: Train the Model

```bash
python -m src.train_model
```

This command:
- Loads data from `data/sample_donors.csv`
- Applies feature engineering
- Trains a CatBoost classifier
- Evaluates performance (Accuracy, ROC-AUC, etc.)
- Saves everything to the `models/` folder

### Step 3: Start the Dashboard

```bash
streamlit run dashboard/app.py
```

The app will open automatically in your web browser.

## Using the Dashboard

### 1. Make Predictions Tab
- Upload a CSV file with donor information
- The model returns a probability score (0.0 – 1.0) for each donor
- Download the full results as CSV

### 2. Model Performance Tab
- View accuracy, precision, recall, and ROC-AUC
- See the confusion matrix

### 3. Explain Predictions Tab
- Select any donor from your uploaded data
- View a SHAP waterfall plot showing which factors most influenced the prediction

### 4. How to Use Tab
- Non-technical guidance written for animal advocacy staff

## Working with Your Own Data

1. Export donor data from your CRM/spreadsheet
2. Ensure it contains the required columns (see dashboard help text)
3. Upload it via the **Make Predictions** tab
4. Review both aggregate metrics and individual SHAP explanations

**Tip**: Start by using `data/sample_donors.csv` to familiarize yourself with the interface before using real data.

## Development Mode

If you are modifying the code:
```bash
# Watch for changes in the dashboard
streamlit run dashboard/app.py --server.runOnSave true
```

For more information, see:
- [`README.md`](../README.md)
- [`CONTRIBUTING.md`](../CONTRIBUTING.md)
- [`SETUP.md`](../SETUP.md)
