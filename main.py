import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)

# ---------------------------------------------------------
# FraudDetection - built around Fraud_detection(1).ipynb
# Dataset columns and feature engineering match the notebook.
# ---------------------------------------------------------

st.set_page_config(
    page_title=" Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: #0b1020; color: #edf2ff; }
    [data-testid="stSidebar"] { background: #10182b; border-right: 1px solid #25314b; }
    [data-testid="stHeader"] { background: rgba(11,16,32,0.9); }
    h1, h2, h3 { font-family: 'Space Grotesk', sans-serif !important; color: #f4f7ff !important; }
    .hero { padding: 8px 0 18px 0; }
    .eyebrow { color: #7c9cff; font-size: 0.75rem; font-weight: 700; letter-spacing: 2px; }
    .subtle { color: #9aa8c7; }
    .metric-card {
        background: linear-gradient(145deg,#17233b,#111a2e);
        border: 1px solid #293957; border-radius: 15px;
        padding: 17px 19px; min-height: 112px;
    }
    .metric-label { color: #9aa8c7; font-size: 0.82rem; margin-bottom: 8px; }
    .metric-value { color: #f5f7ff; font-size: 1.8rem; font-weight: 700; font-family: 'Space Grotesk'; }
    .metric-help { color: #8292b3; font-size: 0.72rem; margin-top: 5px; }
    .section-note { color: #94a3c2; font-size: 0.85rem; margin-top: -8px; }
    div[data-testid="stPlotlyChart"] { background: #111a2e; border: 1px solid #263652; border-radius: 14px; padding: 8px; }
    div[data-testid="stDataFrame"] { border: 1px solid #263652; border-radius: 12px; }
    .stButton button { border-radius: 9px; }
</style>
""", unsafe_allow_html=True)

REQUIRED = {
    "step", "type", "amount", "nameOrig", "oldbalanceOrg",
    "newbalanceOrig", "nameDest", "oldbalanceDest",
    "newbalanceDest", "isFraud"
}
NUMERIC = [
    "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest",
    "newbalanceDest", "balance_change_orig", "balance_change_dest"
]

def money(value):
    return f"₹{value:,.0f}"

def prepare_data(raw):
    missing = REQUIRED - set(raw.columns)
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(sorted(missing)))
    data = raw.copy()
    data["isFraud"] = pd.to_numeric(data["isFraud"], errors="coerce")
    data = data.dropna(subset=["isFraud"])
    data["isFraud"] = data["isFraud"].astype(int)
    data["balance_change_orig"] = data["oldbalanceOrg"] - data["newbalanceOrig"]
    data["balance_change_dest"] = data["newbalanceDest"] - data["oldbalanceDest"]
    return data

@st.cache_data(show_spinner=False)
def train_models(data):
    """Train both classifiers independently on the same stratified test split."""
    y = data["isFraud"]
    X = data.drop(columns=["nameOrig", "nameDest", "isFraud", "step"])

    categorical = ["type"]
    numeric = NUMERIC

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Return a NEW preprocessor for each model so the fitted preprocessing
    # objects are not shared between the two pipelines.
    def create_preprocessor():
        return ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), numeric),
                ("cat", OneHotEncoder(
                    drop="first",
                    handle_unknown="ignore"
                ), categorical)
            ],
            remainder="drop"
        )

    lr = Pipeline([
        ("prep", create_preprocessor()),
        ("clf", LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42
        ))
    ])

    rf = Pipeline([
        ("prep", create_preprocessor()),
        ("clf", RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
            min_samples_leaf=2
        ))
    ])

    lr.fit(X_train, y_train)
    rf.fit(X_train, y_train)

    results = {}
    for name, model in [
        ("Logistic Regression", lr),
        ("Random Forest", rf)
    ]:
        pred = model.predict(X_test)
        prob = model.predict_proba(X_test)[:, 1]

        tn, fp, fn, tp = confusion_matrix(
            y_test, pred, labels=[0, 1]
        ).ravel()

        results[name] = {
            "model": model,
            "pred": pred,
            "prob": prob,
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred, zero_division=0),
            "recall": recall_score(y_test, pred, zero_division=0),
            "f1": f1_score(y_test, pred, zero_division=0),
            "auc": roc_auc_score(y_test, prob),
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "X_test": X_test,
            "y_test": y_test
        }

    return results

def metric_card(label, value, help_text=""):
    st.markdown(
        f"""<div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-help">{help_text}</div>
        </div>""",
        unsafe_allow_html=True
    )

# Sidebar: data input and model selection
st.sidebar.markdown("## 🛡️ Fraud detection")
st.sidebar.caption("used to detect fraud ")
st.sidebar.markdown("---")
uploaded = st.sidebar.file_uploader("Upload Fraud_Analysis_Dataset.csv", type=["csv"])
default_path = st.sidebar.text_input("Or enter CSV path", value="Fraud_Analysis_Dataset.csv")
st.sidebar.caption("Use the same dataset used in your Jupyter notebook.")

try:
    if uploaded is not None:
        raw_df = pd.read_csv(uploaded)
    else:
        raw_df = pd.read_csv(default_path)
    df = prepare_data(raw_df)
except FileNotFoundError:
    st.title("🛡️ Fraud detection ")
    st.info("Upload your `Fraud_Analysis_Dataset.csv` in the sidebar, or place it beside `main.py`.")
    st.markdown("""
    **Expected columns from your notebook:** `step`, `type`, `amount`,
    `nameOrig`, `oldbalanceOrg`, `newbalanceOrig`, `nameDest`,
    `oldbalanceDest`, `newbalanceDest`, `isFraud`.
    """)
    st.stop()
except Exception as exc:
    st.error(f"Could not load the dataset: {exc}")
    st.stop()

if not set(df["isFraud"].unique()).issubset({0, 1}) or df["isFraud"].nunique() < 2:
    st.error("The isFraud column must contain both classes: 0 (legitimate) and 1 (fraud).")
    st.stop()

with st.spinner("Training the Logistic Regression and Random Forest pipelines using your notebook's workflow..."):
    try:
        model_results = train_models(df)
    except Exception as exc:
        st.error(f"Model training failed: {exc}")
        st.stop()

model_choice = st.sidebar.selectbox(
    "Model for dashboard metrics",
    ["Random Forest", "Logistic Regression"],
    index=0
)
chosen = model_results[model_choice]
st.sidebar.markdown("---")
st.sidebar.caption(f"Dataset rows: {len(df):,}")
st.sidebar.caption("Split: stratified 80% train / 20% test")

# Header
st.markdown('<div class="hero"><div class="eyebrow">FINANCIAL TRANSACTION INTELLIGENCE</div></div>', unsafe_allow_html=True)
st.title("Fraud Detection Overview")
st.markdown('<p class="subtle">Machine-learning insights into suspicious mobile financial transactions.</p>', unsafe_allow_html=True)

total = len(df)
fraud_count = int(df["isFraud"].sum())
legit_count = total - fraud_count
fraud_rate = fraud_count / total * 100
fraud_value = df.loc[df["isFraud"] == 1, "amount"].sum()
predicted_fraud = int((chosen["pred"] == 1).sum())
caught_value = chosen["X_test"].loc[(chosen["y_test"] == 1) & (chosen["pred"] == 1), "amount"].sum()
missed_value = chosen["X_test"].loc[(chosen["y_test"] == 1) & (chosen["pred"] == 0), "amount"].sum()

# KPI row
k1, k2, k3, k4 = st.columns(4)
with k1: metric_card("TOTAL TRANSACTIONS", f"{total:,}", "Rows in uploaded dataset")
with k2: metric_card("FRAUDULENT TRANSACTIONS", f"{fraud_count:,}", f"{fraud_rate:.2f}% of all transactions")
with k3: metric_card("MODEL RECALL", f"{chosen['recall']:.4%}", f"{model_choice} · held-out test set")
with k4: metric_card("FRAUD VALUE IN DATA", money(fraud_value), "Sum of known fraudulent transaction amounts")

st.markdown("")
left, right = st.columns([1.05, 1.45], gap="large")

with left:
    st.subheader("Transaction composition")
    pie = pd.DataFrame({
        "Status": ["Legitimate", "Fraudulent"],
        "Transactions": [legit_count, fraud_count]
    })
    fig = px.pie(
        pie, names="Status", values="Transactions", hole=0.70,
        color="Status", color_discrete_map={"Legitimate": "#36B7A5", "Fraudulent": "#F06475"}
    )
    fig.update_traces(textposition="outside", textinfo="percent+label",
                      marker=dict(line=dict(color="#111a2e", width=3)))
    fig.update_layout(
        height=330, margin=dict(t=20,b=20,l=15,r=15),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font_color="#dce5fa", showlegend=False
    )
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("Fraud rate by transaction type")
    by_type = df.groupby("type", as_index=False).agg(
        Transactions=("isFraud", "size"),
        Fraudulent=("isFraud", "sum"),
        Fraud_Rate=("isFraud", "mean")
    )
    by_type["Fraud_Rate"] *= 100
    fig = px.bar(
        by_type.sort_values("Fraud_Rate", ascending=True),
        x="Fraud_Rate", y="type", orientation="h",
        text=by_type.sort_values("Fraud_Rate", ascending=True)["Fraud_Rate"].map(lambda x: f"{x:.1f}%"),
        color="Fraud_Rate", color_continuous_scale=["#287c83", "#657ee8", "#ef6878"],
        hover_data={"Transactions": True, "Fraudulent": True, "Fraud_Rate": ":.2f"}
    )
    fig.update_layout(
        height=330, margin=dict(t=15,b=25,l=10,r=15),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font_color="#dce5fa", coloraxis_showscale=False,
        xaxis_title="Fraud rate (%)", yaxis_title=""
    )
    fig.update_xaxes(gridcolor="#25324a")
    fig.update_yaxes(gridcolor="#25324a")
    st.plotly_chart(fig, use_container_width=True)

st.markdown("---")
col1, col2 = st.columns(2, gap="large")

with col1:
    st.subheader("Fraud activity over time")
    trend = df[df["isFraud"] == 1].groupby("step").size().reset_index(name="Fraud cases")
    if not trend.empty:
        fig = px.area(trend, x="step", y="Fraud cases")
        fig.update_traces(line_color="#f06475", fillcolor="rgba(240,100,117,0.18)")
        fig.update_layout(
            height=300, margin=dict(t=10,b=25,l=10,r=10),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#dce5fa", xaxis_title="Step", yaxis_title="Fraud transactions"
        )
        fig.update_xaxes(gridcolor="#25324a")
        fig.update_yaxes(gridcolor="#25324a")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No fraudulent transactions found in the dataset.")

with col2:
    st.subheader("Transaction amount by status")
    amount_plot = df[["amount", "isFraud"]].copy()
    amount_plot["Status"] = amount_plot["isFraud"].map({0: "Legitimate", 1: "Fraudulent"})
    fig = px.box(
        amount_plot, x="Status", y="amount", color="Status",
        color_discrete_map={"Legitimate": "#36B7A5", "Fraudulent": "#F06475"},
        points=False
    )
    fig.update_layout(
        height=300, margin=dict(t=10,b=25,l=10,r=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font_color="#dce5fa", showlegend=False, xaxis_title="", yaxis_title="Transaction amount"
    )
    fig.update_xaxes(gridcolor="#25324a")
    fig.update_yaxes(gridcolor="#25324a")
    st.plotly_chart(fig, use_container_width=True)

st.markdown("---")
st.subheader("Model performance")
st.markdown(f'<p class="section-note">Held-out test-set results · currently displaying {model_choice}.</p>', unsafe_allow_html=True)

metrics = st.columns(5)
for col, (label, key) in zip(metrics, [
    ("Accuracy", "accuracy"), ("Precision", "precision"), ("Recall", "recall"),
    ("F1-score", "f1"), ("ROC-AUC", "auc")
]):
    with col:
        metric_card(label.upper(), f"{chosen[key]*100:.2f}%", "Test-set metric")

cm_col, summary_col = st.columns([1, 1.35], gap="large")
with cm_col:
    st.markdown("#### Confusion matrix")
    cm = np.array([[chosen["tn"], chosen["fp"]], [chosen["fn"], chosen["tp"]]])
    fig = px.imshow(
        cm, text_auto=True, x=["Predicted legitimate", "Predicted fraud"],
        y=["Actual legitimate", "Actual fraud"],
        color_continuous_scale=["#17233b", "#647ee8"]
    )
    fig.update_layout(
        height=310, margin=dict(t=10,b=10,l=10,r=10),
        paper_bgcolor="rgba(0,0,0,0)", font_color="#dce5fa",
        coloraxis_showscale=False
    )
    st.plotly_chart(fig, use_container_width=True)

with summary_col:
    st.markdown("#### Algorithm comparison")
    compare = pd.DataFrame([
        {"Model": name, "Accuracy": r["accuracy"], "Precision": r["precision"],
         "Recall": r["recall"], "F1-score": r["f1"], "ROC-AUC": r["auc"],
         "False positives": r["fp"], "False negatives": r["fn"]}
        for name, r in model_results.items()
    ])
    display_compare = compare.copy()
    for metric in ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]:
        display_compare[metric] = display_compare[metric].map(lambda x: f"{x:.5f}" if metric == "Recall" else f"{x:.3f}")
    st.dataframe(display_compare, hide_index=True, use_container_width=True)

    best = compare.sort_values("F1-score", ascending=False).iloc[0]
    st.markdown(
        f"""<div class="metric-card">
        <div class="metric-label">BEST MODEL BY F1-SCORE</div>
        <div class="metric-value">{best['Model']}</div>
        <div class="metric-help">F1-score: {best['F1-score']:.3f} · False positives: {int(best['False positives'])} · False negatives: {int(best['False negatives'])}</div>
        </div>""",
        unsafe_allow_html=True
    )

st.markdown("---")
st.subheader("Financial impact on held-out test data")
impact_col1, impact_col2, impact_col3 = st.columns(3)
with impact_col1: metric_card("FRAUD VALUE CAUGHT", money(caught_value), f"{model_choice} · true positive fraud")
with impact_col2: metric_card("FRAUD VALUE MISSED", money(missed_value), "False negative fraud")
with impact_col3: metric_card("FALSE ALARMS", f"{chosen['fp']:,}", "Legitimate transactions flagged as fraud")

st.caption(
    "Methodology follows your notebook: balance-change features, removal of account identifiers "
    "and step from model inputs, StandardScaler + OneHotEncoder, stratified 80/20 split, "
    "Logistic Regression and Random Forest with class_weight='balanced'. "
    "This dashboard retrains both pipelines from the uploaded CSV. Metrics are not hard-coded."
)

with st.expander("View dataset preview and data quality"):
    st.write("First 10 rows")
    st.dataframe(raw_df.head(10), use_container_width=True)
    q1, q2, q3 = st.columns(3)
    q1.metric("Missing cells", f"{int(raw_df.isna().sum().sum()):,}")
    q2.metric("Duplicate rows", f"{int(raw_df.duplicated().sum()):,}")
    q3.metric("Unique transaction types", f"{raw_df['type'].nunique():,}")