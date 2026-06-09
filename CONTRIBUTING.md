# Contributing to Fundraising Intelligence Platform for Animal Advocacy

Thank you for considering contributing to this project! 

This tool exists to help animal advocacy organizations raise more funds to save more lives. Every contribution — code, documentation, data, feedback, or promotion — helps advance that mission.

## Code of Conduct

We follow the [Contributor Covenant Code of Conduct](https://www.contributor-covenant.org/version/2/1/code_of_conduct/). Please be kind, respectful, and constructive.

## How to Contribute

### 1. Reporting Issues

- Use the GitHub Issues tab
- For bugs: Include steps to reproduce, expected vs actual behavior, and error messages
- For feature requests: Explain how the feature would help animal advocacy organizations

### 2. Suggesting Enhancements

We especially welcome ideas that:
- Make the tool more useful for small nonprofits
- Improve SHAP explanations for non-technical users
- Add support for common nonprofit data formats
- Enhance model performance on real fundraising data

### 3. Submitting Pull Requests

**Steps:**

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-improvement`)
3. Make your changes following our code style
4. Add or update tests and documentation where appropriate
5. Ensure the dashboard still runs cleanly (`streamlit run dashboard/app.py`)
6. Submit a Pull Request with a clear description

**Before submitting:**
- Run `python -m src.train_model` to ensure models still work
- Test changes in the Streamlit dashboard
- Update relevant documentation in `docs/`
- Follow existing code style (clean, well-documented, modular)

### Development Setup

See [`SETUP.md`](SETUP.md) for detailed setup instructions.

### Areas Particularly Needing Help

- **Domain expertise**: Real-world nonprofit fundraising data patterns and success stories
- **Frontend/UX**: Making the dashboard even more intuitive for non-technical animal advocates
- **ML improvements**: Better feature engineering, handling class imbalance, or transfer learning from other causes
- **Documentation**: More guides, video tutorials, or translations
- **Testing**: Unit tests and integration tests for the ML pipeline

### Attribution

All contributors will be acknowledged in the README and release notes.

---

**Thank you for helping animals through technology.**

This project is only possible because of people like you.

*— The Fundraising Intelligence Platform Team*
