
# 🛡️ Fraud Detection & Financial Transaction Analytics Dashboard

**An interactive machine-learning-based fraud detection dashboard for analyzing financial transactions, identifying suspicious activities, comparing classification models, and understanding the financial impact of fraud.**

Built with **Python, Streamlit, Pandas, NumPy, Plotly, and Scikit-learn**, this application combines financial transaction analysis, machine learning, and interactive data visualization to explore fraudulent transaction patterns and evaluate fraud detection models.

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Machine Learning Models](#machine-learning-models)
- [Data Preprocessing & Feature Engineering](#data-preprocessing--feature-engineering)
- [Evaluation Metrics](#evaluation-metrics)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Why I Built This](#why-i-built-this)
- [Future Improvements](#future-improvements)
- [Disclaimer](#disclaimer)

---

## Overview

**Fraud Detection** brings together several areas of data science into a single interactive application:

**Financial Transaction Analysis + Statistics + Machine Learning + Data Visualization + Financial Impact Analysis**

The application uses historical financial transaction data to distinguish between legitimate and fraudulent transactions. It implements two classification algorithms, Logistic Regression and Random Forest, and compares their performance using multiple evaluation metrics.

Instead of focusing only on model accuracy, the dashboard also explores fraud distribution, transaction behaviour, fraud activity over time, and the financial value of detected and missed fraudulent transactions.

---

## Features

### 📊 Analyze Financial Transactions

Explore the overall structure and behaviour of financial transactions through interactive dashboard metrics:

- Total number of transactions
- Number of fraudulent transactions
- Percentage of fraudulent transactions
- Total value of fraudulent transactions
- Dataset preview and data quality analysis

### 🔍 Explore Fraud Patterns

Understand how fraudulent activities are distributed across different transaction categories:

- Legitimate vs. fraudulent transaction distribution
- Fraud rate by transaction type
- Fraudulent transaction activity over time
- Transaction amount comparison by fraud status

These visualizations help identify patterns in transaction behaviour and understand how fraud is distributed throughout the dataset.

### 🤖 Machine Learning-Based Fraud Detection

The application implements two supervised machine learning classification algorithms:

**1. Logistic Regression**

A classification algorithm used to predict whether a financial transaction is fraudulent or legitimate. Balanced class weights are applied to account for the imbalanced distribution of transaction classes.

**2. Random Forest Classifier**

An ensemble learning algorithm that combines multiple decision trees to classify transactions. The implementation uses 300 estimators, balanced class weights, and a minimum leaf size of 2.

Both models are trained and evaluated using the same stratified 80:20 train-test split.

### ⚖️ Compare Machine Learning Models

The dashboard provides a side-by-side comparison of Logistic Regression and Random Forest using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- False positives
- False negatives

Users can also select which model's performance metrics and financial impact analysis they want to explore.

### 📉 Evaluate Model Performance

A dedicated model evaluation section provides:

| Metric | What It Measures |
|---|---|
| Accuracy | Overall proportion of correctly classified transactions |
| Precision | How many predicted fraudulent transactions are actually fraudulent |
| Recall | How many actual fraudulent transactions are correctly identified |
| F1-Score | Balance between precision and recall |
| ROC-AUC | Ability of the model to distinguish between fraud and legitimate transactions |
| Confusion Matrix | Distribution of correct and incorrect predictions |

Since fraudulent transactions generally represent a small proportion of financial datasets, precision and recall are particularly important when evaluating fraud detection performance.

### 💰 Analyze Financial Impact

Beyond classification metrics, the dashboard examines the financial implications of model predictions:

- **Fraud Value Caught:** Total value of fraudulent transactions correctly identified by the model.
- **Fraud Value Missed:** Total value of fraudulent transactions incorrectly classified as legitimate.
- **False Alarms:** Number of legitimate transactions incorrectly flagged as fraudulent.

This provides a financial perspective on model performance rather than relying exclusively on statistical evaluation metrics.

---

## Machine Learning Models

| Model | Configuration |
|---|---|
| Logistic Regression | Balanced class weights, maximum 1000 iterations |
| Random Forest | 300 estimators, balanced class weights, minimum leaf size of 2 |

Both models use independent preprocessing pipelines and the same stratified train-test split for evaluation.

---

## Data Preprocessing & Feature Engineering

The dataset undergoes preprocessing before model training.

Two additional features are created to capture changes in account balances:

- `balance_change_orig`: Difference between the original account balance before and after the transaction.
- `balance_change_dest`: Difference between the destination account balance after and before the transaction.

Account identifiers (`nameOrig` and `nameDest`) and the `step` column are excluded from model inputs.

The preprocessing workflow includes:

- StandardScaler for numerical feature standardization.
- OneHotEncoder for categorical transaction type encoding.
- Stratified 80:20 train-test splitting.
- Balanced class weights to address class imbalance.

---

## Evaluation Metrics

The machine learning models are evaluated using:

- **Accuracy:** Measures the proportion of correctly classified transactions.
- **Precision:** Measures how many transactions predicted as fraudulent are actually fraudulent.
- **Recall:** Measures how many actual fraudulent transactions are successfully identified.
- **F1-Score:** Represents the balance between precision and recall.
- **ROC-AUC:** Evaluates the model's ability to distinguish between fraudulent and legitimate transactions.
- **Confusion Matrix:** Shows true positives, true negatives, false positives, and false negatives.

---

## Technology Stack

| Area | Technology |
|---|---|
| Programming | Python |
| Dashboard | Streamlit |
| Data Analysis | Pandas |
| Numerical Computing | NumPy |
| Data Visualization | Plotly |
| Machine Learning | Scikit-learn |
| Data Input | CSV |

---

## Project Structure

```text
fraud-detection/
│
├── main.py
├── Fraud_Analysis_Dataset.csv
├── Fraud_detection(1).ipynb
├── requirements.txt
└── README.md
```

---

## Getting Started

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Navigate to the project directory:

```bash
cd fraud-detection
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Application

```bash
streamlit run main.py
```

The dashboard will open automatically in your browser.

### 4. Upload the Dataset

Upload `Fraud_Analysis_Dataset.csv` using the file uploader in the dashboard sidebar, or provide the local CSV file path.

The application will preprocess the dataset, train both machine learning models, and generate dashboard visualizations and evaluation metrics.

---

## Why I Built This

This project explores how **machine learning and data analytics can be applied to real-world financial fraud detection problems**.

I wanted to go beyond simply training a classification model and develop an interactive application that connects data preprocessing, feature engineering, model evaluation, and financial analysis.

Through this project, I explored how different classification algorithms perform on imbalanced financial transaction data and how metrics such as precision, recall, and F1-score can provide a better understanding of fraud detection performance.

It also helped me gain practical experience in building end-to-end machine learning applications and presenting analytical results through an interactive dashboard.

---

## Future Improvements

- Implement advanced classification algorithms such as XGBoost.
- Explore anomaly detection techniques for identifying unusual transaction behaviour.
- Perform hyperparameter tuning to improve model performance.
- Introduce adjustable classification thresholds.
- Develop real-time fraud detection capabilities.
- Add downloadable fraud analysis reports.
- Deploy the application for wider accessibility.

---

## Disclaimer

This project is developed for **educational, analytical, and machine learning research purposes only**. The predictions generated by the models are experimental and should not be considered definitive fraud determinations or used as the sole basis for real-world financial decisions.

---

**Project Domain:** Data Science | Machine Learning | Financial Analytics

**Framework:** Streamlit

**Models:** Logistic Regression | Random Forest
