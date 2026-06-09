# 🐾 Fundraising Intelligence Platform for Animal Advocacy

**AI-powered donor intelligence to help animal advocacy organizations maximize donations and save more lives.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B.svg)](https://streamlit.io)
[![CatBoost](https://img.shields.io/badge/ML-CatBoost-%2300A651)](https://catboost.ai)
[![SHAP](https://img.shields.io/badge/Explainability-SHAP-orange)](https://shap.readthedocs.io)

---

## Mission & Goal

Animal advocacy organizations fight tirelessly for animal rights, welfare, and liberation — but they often do so with limited resources and data-driven tools. 

The **Fundraising Intelligence Platform** uses machine learning to change that. By predicting donor behavior, explaining *why* someone is likely to give, and providing an intuitive dashboard, we help nonprofits:

- Identify high-propensity donors with confidence
- Understand the key drivers behind donor decisions (via SHAP explainability)
- Focus limited resources on the most promising opportunities
- Maximize impact per donation — so more animals can be rescued, protected, and given better lives

> **"Technology in service of compassion."**

This project is built **by** the animal advocacy community **for** the animal advocacy community.

## Key Features

### Current (MVP)
- **Donor Propensity Scoring** — Predict likelihood of future donations using CatBoost
- **SHAP Explainability** — Understand *why* the model made each prediction
- **Interactive Streamlit Dashboard** — No-code interface designed for nonprofit staff
- **Model Performance Metrics** — Accuracy, Precision, Recall, ROC-AUC with confusion matrix
- **Professional Documentation** — Ready for open-source collaboration

### Roadmap
- Campaign optimization engine
- Donor lifetime value (LTV) prediction
- Automated report generation for grant proposals
- Integration with common nonprofit CRMs (EveryAction, Salesforce Nonprofit Cloud)
- Multi-organization model fine-tuning

## Tech Stack

- **Core Language**: Python 3.9+
- **ML**: CatBoost (primary), scikit-learn, SHAP
- **Dashboard**: Streamlit + Plotly
- **Data**: pandas, NumPy
- **Model Management**: joblib, config-driven architecture (`config.yaml`)
- **Documentation**: Markdown

## Quick Start

See [`SETUP.md`](SETUP.md) for detailed instructions.

**One-command setup (after cloning):**
```bash
pip install -r requirements.txt
python -m src.train_model
streamlit run dashboard/app.py
```

## Project Structure

See [`docs/project_structure.md`](docs/project_structure.md) for a complete overview.

## How to Contribute

We welcome contributions from developers, data scientists, animal advocates, nonprofit staff, and domain experts.

Please read [`CONTRIBUTING.md`](CONTRIBUTING.md) before submitting Pull Requests.

**Ways to contribute:**
- Improve the ML models with real (anonymized) nonprofit data
- Enhance the Streamlit dashboard UX
- Add new features (campaign optimization, LTV prediction)
- Improve documentation and non-technical guides
- Share the project with animal advocacy organizations

## License

This project is licensed under the **MIT License** — see [`LICENSE`](LICENSE) for details.

You are free to use, modify, and deploy this tool to help animals.

---

**Built with love for the animals and the brave humans fighting for them.**

If this project helps your organization, please:
- Star the repository
- Share it with other animal advocacy groups
- Consider contributing your anonymized data or expertise

*Together, we turn data into donations — and donations into rescued animals.*

---
**Fundraising Intelligence Platform for Animal Advocacy** • Open Source for Good
