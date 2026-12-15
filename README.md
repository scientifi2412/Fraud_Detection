# Fraud Detection Dashboard

A Streamlit application and Jupyter notebook for exploring simulated financial transactions and comparing machine-learning classifiers for fraud detection. The dashboard reads `Fraud_Analysis_Dataset.csv`, prepares transaction balance-change features, and trains Logistic Regression and Random Forest models to show fraud patterns and held-out test-set metrics.

## Why use it?

- Explore transaction volume, fraud rates, transaction types, and fraud activity over time.
- Compare model accuracy, precision, recall, F1-score, ROC-AUC, and confusion matrices.
- Review estimated fraud amounts caught or missed and legitimate transactions flagged.
- Upload a CSV of your own, provided it has the required columns and both fraud classes.
- Inspect the original analysis in [Fraud_detection_capstone.ipynb](Fraud_detection_capstone.ipynb).

This is an educational analysis tool, not a production fraud-detection service. The dashboard retrains both models from the selected CSV; it does not load the `.pkl` model files included in the repository.

## Get started

### Requirements

- Python and pip
- A CSV with the required transaction fields (the repository includes `Fraud_Analysis_Dataset.csv`)

### Install and run the dashboard

From the repository root, create and activate a virtual environment, then install dependencies:

```shell
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS or Linux:

```shell
source .venv/bin/activate
```

Install the requirements and launch Streamlit:

```shell
pip install -r requirements.txt
streamlit run main.py
```

Open the local URL printed by Streamlit. By default, the app reads `Fraud_Analysis_Dataset.csv` from the current directory. Use the sidebar to upload another CSV or enter a CSV path.

The CSV must include these columns:

```text
step, type, amount, nameOrig, oldbalanceOrg, newbalanceOrig,
nameDest, oldbalanceDest, newbalanceDest, isFraud
```

`isFraud` must contain both `0` (legitimate) and `1` (fraudulent) rows. Account identifiers and `step` are excluded from model inputs; balance-change features are derived from the origin and destination balances. Models use a stratified 80/20 train/test split.

### Explore the notebook (optional)

The notebook includes exploratory analysis and model training. Install Jupyter and the notebook's visualization dependencies in the active environment, then start Jupyter:

```shell
pip install jupyter matplotlib seaborn
jupyter notebook Fraud_detection_capstone.ipynb
```

Run it from the repository root so its relative dataset path resolves.

## Help and documentation

- See [description.txt](description.txt) for the dataset field descriptions.
- Open a [GitHub issue](https://github.com/scientifi2412/Fraud_Detection/issues) for bugs or usage questions.
- Browse the [repository](https://github.com/scientifi2412/Fraud_Detection) for the source, notebook, and project history.

## Maintainers and contributions

The project is maintained by [scientifi2412](https://github.com/scientifi2412). 
Suggestions, feedback, and contributions are welcome. If you would like to improve the project, feel free to open an issue to discuss your proposed changes or submit a pull request with a clear description of the improvements.
For significant changes, please discuss them through an issue before submitting a pull request.

## License

No license file is currently included. Check with the maintainers before reusing or distributing this project's code or data.

