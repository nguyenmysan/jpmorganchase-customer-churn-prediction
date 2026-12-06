
from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.express as px

# ==================================================
# APPLICATION CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Bank Customer Retention Analytics",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"

# ==================================================
# PROFESSIONAL BANKING THEME
# ==================================================

st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    [data-testid="stMetric"] {
        background-color: #192B42;
        border: 1px solid #304762;
        padding: 20px;
        border-radius: 12px;
    }

    [data-testid="stMetricValue"] {
        color: #85B8EF;
        font-weight: 700;
    }

    h1, h2, h3 {
        letter-spacing: -0.5px;
    }
</style>
""", unsafe_allow_html=True)

# ==================================================
# LOAD PROJECT DATA
# ==================================================

@st.cache_data
def load_data():
    return pd.read_csv(DATA / "train.csv")


@st.cache_data
def load_metrics():
    return pd.read_csv(REPORTS / "final_test_metrics.csv")


try:
    df = load_data()
    metrics = load_metrics()

    rf = metrics.loc[
        (metrics["model"] == "Random Forest")
        & (metrics["threshold"].round(2) == 0.30)
    ].iloc[0]

except (FileNotFoundError, KeyError, IndexError, ValueError) as exc:
    st.error(f"Unable to load project data: {exc}")
    st.stop()

# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.title("🏦 Retention Analytics")
    st.caption("Banking Decision Support Platform")

    st.divider()

    st.markdown("**WORKSPACE**")
    st.markdown("Executive Overview")

    st.divider()

    st.markdown("**MODEL CONFIGURATION**")
    st.write("Random Forest Classifier")
    st.write("Decision threshold: 0.30")

    st.divider()

    st.markdown("**PROJECT INFORMATION**")
    st.caption("Independent academic case study")
    st.caption("Synthetic customer data")
    st.caption("Developed by Nguyen My San")

# ==================================================
# EXECUTIVE OVERVIEW
# ==================================================

st.title("Bank Customer Retention Analytics")
st.subheader("Executive Overview")

st.caption(
    "Predictive modeling, financial analysis, and strategic "
    "decision support for customer retention management."
)

st.info(
    "Business objective: identify high-risk customer records, "
    "prioritize retention outreach, and evaluate potential "
    "campaign value under defined financial assumptions."
)

# ==================================================
# KEY PERFORMANCE INDICATORS
# ==================================================

st.markdown("### Key Performance Indicators")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Dataset Records",
    f"{len(df):,}"
)

c2.metric(
    "Observed Churn Rate",
    f"{df['Exited'].mean():.2%}"
)

c3.metric(
    "Test ROC-AUC",
    f"{rf['roc_auc']:.2%}"
)

c4.metric(
    "Test Recall",
    f"{rf['recall']:.2%}"
)

c5, c6, c7, c8 = st.columns(4)

c5.metric(
    "Flagged Test Records",
    f"{int(rf['contacts']):,}"
)

c6.metric(
    "Test Precision",
    f"{rf['precision']:.2%}"
)

c7.metric(
    "Expected Retained",
    f"{rf['expected_retained']:,.1f}"
)

c8.metric(
    "Estimated Net Value",
    f"${rf['estimated_net_value']:,.0f}"
)

st.caption(
    "Model metrics are based on the held-out test dataset. "
    "Financial values represent hypothetical scenario estimates, "
    "not observed business outcomes."
)

st.divider()

# ==================================================
# CUSTOMER BEHAVIOR AND CHURN ANALYSIS
# ==================================================

st.header("Customer Behavior & Churn Analysis")

st.caption(
    "Exploratory analysis of customer churn patterns, "
    "membership activity, age groups, and product holdings."
)

left, right = st.columns(2)

# Customer churn distribution

with left:

    churn = (
        df["Exited"]
        .map({0: "Retained", 1: "Churned"})
        .value_counts()
        .rename_axis("Status")
        .reset_index(name="Records")
    )

    fig = px.pie(
        churn,
        names="Status",
        values="Records",
        hole=0.65,
        title="Customer Churn Distribution",
        color="Status",
        color_discrete_map={
            "Retained": "#4A90E2",
            "Churned": "#F87171",
        },
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0D1B2E",
        plot_bgcolor="#0D1B2E",
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

# Customer activity analysis

with right:

    activity = (
        df.groupby("IsActiveMember")["Exited"]
        .mean()
        .mul(100)
        .reset_index(name="Churn Rate")
    )

    activity["Membership"] = activity["IsActiveMember"].map(
        {0: "Inactive", 1: "Active"}
    )

    fig = px.bar(
        activity,
        x="Membership",
        y="Churn Rate",
        color="Membership",
        title="Churn Rate by Customer Activity",
        text_auto=".2f",
        color_discrete_map={
            "Inactive": "#F87171",
            "Active": "#4A90E2",
        },
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0D1B2E",
        plot_bgcolor="#0D1B2E",
        showlegend=False,
        yaxis_title="Churn Rate (%)",
        xaxis_title="Membership Status",
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

# ==================================================
# CUSTOMER SEGMENTATION
# ==================================================

left, right = st.columns(2)

# Age segmentation

with left:

    age_groups = pd.cut(
        df["Age"],
        bins=[0, 30, 40, 50, 60, float("inf")],
        labels=["≤30", "31–40", "41–50", "51–60", ">60"],
    )

    age = (
        df.assign(AgeGroup=age_groups)
        .groupby("AgeGroup", observed=True)["Exited"]
        .mean()
        .mul(100)
        .reset_index(name="Churn Rate")
    )

    age["AgeGroup"] = age["AgeGroup"].astype(str)

    fig = px.bar(
        age,
        x="AgeGroup",
        y="Churn Rate",
        title="Churn Rate by Age Group",
        text_auto=".2f",
        color="Churn Rate",
        color_continuous_scale="Blues",
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0D1B2E",
        plot_bgcolor="#0D1B2E",
        coloraxis_showscale=False,
        xaxis_title="Age Group",
        yaxis_title="Churn Rate (%)",
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

# Product segmentation

with right:

    products = (
        df.groupby("NumOfProducts")["Exited"]
        .mean()
        .mul(100)
        .reset_index(name="Churn Rate")
    )

    products["NumOfProducts"] = (
        products["NumOfProducts"].astype(str)
    )

    fig = px.bar(
        products,
        x="NumOfProducts",
        y="Churn Rate",
        title="Churn Rate by Number of Products",
        text_auto=".2f",
        color="Churn Rate",
        color_continuous_scale="Blues",
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0D1B2E",
        plot_bgcolor="#0D1B2E",
        coloraxis_showscale=False,
        xaxis_title="Number of Products",
        yaxis_title="Churn Rate (%)",
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

# ==================================================
# BUSINESS INSIGHTS
# ==================================================

st.markdown("### Key Business Insights")

inactive_rate = df.loc[
    df["IsActiveMember"] == 0, "Exited"
].mean()

active_rate = df.loc[
    df["IsActiveMember"] == 1, "Exited"
].mean()

activity_ratio = (
    inactive_rate / active_rate
    if active_rate > 0 else float("nan")
)

highest_age = age.loc[age["Churn Rate"].idxmax()]
highest_product = products.loc[
    products["Churn Rate"].idxmax()
]

i1, i2, i3 = st.columns(3)

with i1:

    st.metric(
        "Inactive-to-Active Churn Ratio",
        f"{activity_ratio:.2f}x"
    )

    st.write(
        f"Inactive records show a churn rate of "
        f"{inactive_rate:.2%}, compared with "
        f"{active_rate:.2%} for active records."
    )

with i2:

    st.metric(
        "Highest-Churn Age Group",
        highest_age["AgeGroup"]
    )

    st.write(
        f"This age group has an observed churn rate of "
        f"{highest_age['Churn Rate']:.2f}%."
    )

with i3:

    st.metric(
        "Highest-Churn Product Segment",
        f"{highest_product['NumOfProducts']} Products"
    )

    st.write(
        f"This product segment has an observed churn rate of "
        f"{highest_product['Churn Rate']:.2f}%."
    )

st.caption(
    "These patterns are descriptive associations, not causal "
    "effects. Segment sizes and potential fairness implications "
    "should be considered before operational decisions."
)

st.divider()

# ==================================================
# PREDICTIVE MODEL PERFORMANCE
# ==================================================

st.header("Predictive Model Performance")

st.caption(
    "Comparison of Logistic Regression and Random Forest "
    "using the held-out test dataset."
)

comparison = metrics[
    metrics["threshold"].round(2) == 0.50
].copy()

fig = px.bar(
    comparison,
    x="model",
    y=[
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
    ],
    barmode="group",
    title="Held-Out Test Model Comparison — Threshold 0.50",
    labels={
        "model": "Machine Learning Model",
        "value": "Performance Score",
        "variable": "Metric",
    },
    color_discrete_sequence=[
        "#4A90E2",
        "#85B8EF",
        "#34D399",
        "#FBBF24",
        "#A78BFA",
    ],
)

fig.update_layout(
    template="plotly_dark",
    paper_bgcolor="#0D1B2E",
    plot_bgcolor="#0D1B2E",
    yaxis_range=[0, 1],
)

st.plotly_chart(
    fig,
    width="stretch"
)

# Model comparison table

display_metrics = metrics[
    [
        "model",
        "threshold",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
    ]
].copy()

display_metrics = display_metrics.rename(
    columns={
        "model": "Model",
        "threshold": "Threshold",
        "accuracy": "Accuracy",
        "precision": "Precision",
        "recall": "Recall",
        "f1": "F1 Score",
        "roc_auc": "ROC-AUC",
    }
)

st.dataframe(
    display_metrics.round(4),
    width="stretch",
    hide_index=True,
)

st.success(
    "Selected model: Random Forest with a validation-based "
    "decision threshold of 0.30."
)

# Threshold comparison

st.markdown("### Decision Threshold Analysis")

rf_default = metrics.loc[
    (metrics["model"] == "Random Forest")
    & (metrics["threshold"].round(2) == 0.50)
]

if not rf_default.empty:

    rf_default = rf_default.iloc[0]

    recall_gain = (
        rf["recall"] - rf_default["recall"]
    ) * 100

    additional_tp = int(
        rf["true_positives"]
        - rf_default["true_positives"]
    )

    additional_value = (
        rf["estimated_net_value"]
        - rf_default["estimated_net_value"]
    )

    t1, t2, t3 = st.columns(3)

    t1.metric(
        "Recall Improvement",
        f"+{recall_gain:.2f} pp"
    )

    t2.metric(
        "Additional True Positives",
        f"+{additional_tp:,}"
    )

    t3.metric(
        "Additional Estimated Net Value",
        f"${additional_value:,.0f}"
    )

    st.caption(
        "Comparison of Random Forest at thresholds 0.30 and 0.50 "
        "on the held-out test dataset. Financial differences "
        "are based on the same hypothetical base assumptions."
    )

st.divider()

# ==================================================
# RETENTION CAMPAIGN ECONOMICS
# ==================================================

st.header("Retention Campaign Economics")

st.caption(
    "Financial sensitivity analysis under conservative, "
    "base, and optimistic retention scenarios."
)

contacts = int(rf["contacts"])
true_positives = int(rf["true_positives"])

scenarios = pd.DataFrame({
    "Scenario": [
        "Conservative",
        "Base",
        "Optimistic",
    ],
    "Cost per Contact": [15, 10, 5],
    "Retention Success Rate": [0.10, 0.20, 0.30],
    "Value per Retained Customer": [150, 200, 300],
})

scenarios["Campaign Cost"] = (
    contacts * scenarios["Cost per Contact"]
)

scenarios["Expected Retained"] = (
    true_positives
    * scenarios["Retention Success Rate"]
)

scenarios["Expected Benefit"] = (
    scenarios["Expected Retained"]
    * scenarios["Value per Retained Customer"]
)

scenarios["Estimated Net Value"] = (
    scenarios["Expected Benefit"]
    - scenarios["Campaign Cost"]
)

scenarios["Outcome"] = scenarios[
    "Estimated Net Value"
].apply(
    lambda value: "Positive" if value >= 0 else "Negative"
)

fig = px.bar(
    scenarios,
    x="Scenario",
    y="Estimated Net Value",
    color="Outcome",
    text_auto="$,.0f",
    title="Financial Sensitivity Analysis",
    color_discrete_map={
        "Positive": "#34D399",
        "Negative": "#F87171",
    },
)

fig.update_layout(
    template="plotly_dark",
    paper_bgcolor="#0D1B2E",
    plot_bgcolor="#0D1B2E",
    showlegend=False,
    yaxis_title="Estimated Net Value (USD)",
)

st.plotly_chart(
    fig,
    width="stretch"
)

# Financial scenario table

financial_table = scenarios.drop(
    columns=["Outcome"]
).copy()

financial_table["Retention Success Rate"] = (
    financial_table["Retention Success Rate"]
    .map(lambda value: f"{value:.0%}")
)

currency_columns = [
    "Cost per Contact",
    "Value per Retained Customer",
    "Campaign Cost",
    "Expected Benefit",
    "Estimated Net Value",
]

for column in currency_columns:

    financial_table[column] = financial_table[column].map(
        lambda value: f"${value:,.0f}"
    )

financial_table["Expected Retained"] = (
    financial_table["Expected Retained"].round(1)
)

st.dataframe(
    financial_table,
    width="stretch",
    hide_index=True,
)

# Financial KPIs

break_even = (
    contacts * 10 / (true_positives * 200)
    if true_positives > 0 else float("nan")
)

base_cost = contacts * 10
base_net = rf["estimated_net_value"]

roi = (
    base_net / base_cost
    if base_cost > 0 else float("nan")
)

a, b, c, d = st.columns(4)

a.metric(
    "Base Campaign Cost",
    f"${base_cost:,}"
)

b.metric(
    "Base Net Value",
    f"${base_net:,.0f}"
)

c.metric(
    "Break-Even Retention Rate",
    f"{break_even:.2%}"
)

d.metric(
    "Estimated Campaign ROI",
    f"{roi:.2%}"
)

st.warning(
    "Financial outcomes are hypothetical and depend on campaign "
    "costs, incremental retention effectiveness, and customer "
    "value. The model does not estimate the causal effect of "
    "retention interventions. Flagged records may include "
    "repeated customer IDs."
)

st.divider()

# ==================================================
# CUSTOMER RETENTION STRATEGY
# ==================================================

st.header("Customer Retention Strategy")

st.caption(
    "Risk-based outreach recommendations using the selected "
    "Random Forest model and decision threshold."
)

high, medium, low = st.columns(3)

with high:

    st.error("HIGH RISK — ≥ 70%")

    st.markdown("**Priority Outreach**")

    st.write(
        "Prioritize personalized outreach, investigate service "
        "issues, and review eligible retention offers."
    )

with medium:

    st.warning("MEDIUM RISK — 30% to < 70%")

    st.markdown("**Targeted Engagement**")

    st.write(
        "Provide relevant product education, targeted "
        "communication, and account reviews."
    )

with low:

    st.success("LOW RISK — < 30%")

    st.markdown("**Standard Engagement**")

    st.write(
        "Maintain service quality, standard engagement, "
        "and customer satisfaction monitoring."
    )

st.markdown("### Recommended Business Implementation")

st.info(
    "Conduct a controlled retention pilot using authorized "
    "representative data, customer deduplication, eligibility "
    "checks, contact preferences, and randomized treatment "
    "and control groups."
)

st.markdown("""
**Pilot evaluation priorities**

- Incremental customer retention.
- Campaign cost and realized net value.
- Customer satisfaction and complaints.
- Contact opt-outs and eligibility.
- Performance and outcomes across customer segments.
""")

# ==================================================
# MODEL LIMITATIONS
# ==================================================

st.divider()

with st.expander("Model Limitations & Responsible Use"):

    st.markdown("""
    - The dataset is synthetic and does not represent actual
      JPMorgan Chase customer records.
    - Model scores are not guaranteed to be calibrated
      probabilities.
    - Customer IDs may occur multiple times in the dataset.
    - Financial projections depend on hypothetical assumptions.
    - Churn predictions do not establish causal relationships.
    - Age and other customer characteristics require appropriate
      fairness and compliance review.
    - The model requires validation on authorized representative
      data before operational deployment.
    """)

# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "Bank Customer Retention Analytics | Nguyen My San"
)

st.caption(
    "Independent hypothetical academic case study. "
    "Not affiliated with JPMorgan Chase."
)
