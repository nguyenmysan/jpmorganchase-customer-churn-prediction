
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Retention Campaign Simulator",
    page_icon="🏦",
    layout="wide"
)

ROOT = Path(__file__).resolve().parents[2]

st.markdown("""
<style>
[data-testid="stMetric"] {
    background-color: #192B3E;
    border: 1px solid #30465B;
    padding: 20px;
    border-radius: 12px;
}
[data-testid="stMetricValue"] {
    color: #8AB8E8;
    font-weight: 700;
}
</style>
""", unsafe_allow_html=True)

# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.markdown("## 🏦 Retention Analytics")
    st.caption("Banking Decision Support Platform")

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
# PAGE HEADER
# ==================================================

st.title("Retention Campaign Simulator")

st.caption(
    "Interactive financial planning and strategic decision "
    "support for customer retention campaigns."
)

st.info(
    "Configure campaign assumptions to evaluate potential "
    "retention outcomes, estimated financial returns, "
    "and break-even requirements."
)

# ==================================================
# LOAD MODEL EVALUATION RESULTS
# ==================================================

metrics_path = ROOT / "reports" / "final_test_metrics.csv"

if not metrics_path.exists():
    st.error("Final test metrics file was not found.")
    st.stop()

metrics = pd.read_csv(metrics_path)

selected = metrics[
    (metrics["model"] == "Random Forest")
    & (metrics["threshold"].round(2) == 0.30)
]

if selected.empty:
    st.error("Selected model evaluation results were not found.")
    st.stop()

row = selected.iloc[0]

flagged_records = int(row["contacts"])
true_positives = int(row["true_positives"])
precision = true_positives / flagged_records

# ==================================================
# CAMPAIGN REFERENCE
# ==================================================

st.header("Campaign Reference")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Flagged Test Records",
    f"{flagged_records:,}"
)

c2.metric(
    "True Positives",
    f"{true_positives:,}"
)

c3.metric(
    "Test Precision",
    f"{precision:.2%}"
)

c4.metric(
    "Decision Threshold",
    "0.30"
)

st.caption(
    "Reference metrics are based on the held-out test dataset. "
    "Flagged records may include repeated customer IDs."
)

st.divider()

# ==================================================
# CAMPAIGN CONFIGURATION
# ==================================================

st.header("1. Campaign Configuration")

st.caption(
    "Adjust financial assumptions to simulate different "
    "retention campaign strategies."
)

scenario_options = {
    "Conservative": (15.0, 10, 150),
    "Base": (10.0, 20, 200),
    "Optimistic": (5.0, 30, 300)
}

scenario_name = st.selectbox(
    "Campaign Scenario",
    ["Base", "Conservative", "Optimistic", "Custom"]
)

if scenario_name == "Custom":
    default_cost = 10.0
    default_rate = 20
    default_value = 200
else:
    default_cost, default_rate, default_value = (
        scenario_options[scenario_name]
    )

left, right = st.columns(2)

with left:

    budget = st.number_input(
        "Campaign Budget ($)",
        min_value=0.0,
        max_value=1000000.0,
        value=float(flagged_records * default_cost),
        step=1000.0,
        key=f"budget_{scenario_name}"
    )

    cost_per_contact = st.slider(
        "Cost per Contact ($)",
        min_value=1.0,
        max_value=50.0,
        value=default_cost,
        step=1.0,
        key=f"cost_{scenario_name}"
    )

with right:

    retention_rate = st.slider(
        "Incremental Retention Success Rate (%)",
        min_value=0,
        max_value=100,
        value=default_rate,
        key=f"rate_{scenario_name}"
    ) / 100

    customer_value = st.slider(
        "Value per Retained Customer ($)",
        min_value=50,
        max_value=1000,
        value=default_value,
        step=25,
        key=f"value_{scenario_name}"
    )

# ==================================================
# FINANCIAL CALCULATIONS
# ==================================================

contacts = min(
    int(budget // cost_per_contact),
    flagged_records
)

estimated_true_positives = contacts * precision

expected_retained = (
    estimated_true_positives * retention_rate
)

campaign_cost = contacts * cost_per_contact

expected_benefit = (
    expected_retained * customer_value
)

net_value = expected_benefit - campaign_cost

remaining_budget = budget - campaign_cost

roi = (
    net_value / campaign_cost * 100
    if campaign_cost > 0
    else None
)

break_even_rate = (
    campaign_cost
    / (estimated_true_positives * customer_value)
    if estimated_true_positives > 0
    else None
)

coverage_rate = contacts / flagged_records

# ==================================================
# CAMPAIGN RESULTS
# ==================================================

st.divider()

st.header("2. Estimated Campaign Outcomes")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Planned Contacts",
    f"{contacts:,}"
)

c2.metric(
    "Expected Retained",
    f"{expected_retained:,.1f}"
)

c3.metric(
    "Campaign Cost",
    f"${campaign_cost:,.0f}"
)

c4.metric(
    "Expected Benefit",
    f"${expected_benefit:,.0f}"
)

c5, c6, c7, c8 = st.columns(4)

c5.metric(
    "Estimated Net Value",
    f"${net_value:,.0f}"
)

c6.metric(
    "Estimated Campaign ROI",
    f"{roi:.2f}%" if roi is not None else "N/A"
)

c7.metric(
    "Break-Even Retention Rate",
    f"{break_even_rate:.2%}"
    if break_even_rate is not None else "N/A"
)

c8.metric(
    "Remaining Budget",
    f"${remaining_budget:,.0f}"
)

st.markdown("**Flagged Record Coverage**")

st.progress(coverage_rate)

st.caption(
    f"{contacts:,} of {flagged_records:,} flagged records "
    f"covered by the current budget ({coverage_rate:.2%})."
)

st.caption(
    "Partial campaigns assume the same precision as "
    "the complete flagged test population."
)

# ==================================================
# FINANCIAL PERFORMANCE
# ==================================================

st.divider()

st.header("3. Financial Performance")

fig = go.Figure(
    go.Bar(
        x=[
            "Campaign Cost",
            "Expected Benefit",
            "Estimated Net Value"
        ],
        y=[
            campaign_cost,
            expected_benefit,
            net_value
        ],
        marker_color=[
            "#60A5FA",
            "#34D399",
            "#34D399" if net_value >= 0 else "#F87171"
        ],
        text=[
            f"${campaign_cost:,.0f}",
            f"${expected_benefit:,.0f}",
            f"${net_value:,.0f}"
        ],
        textposition="outside",
        cliponaxis=False
    )
)

fig.update_layout(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    yaxis_title="Estimated Financial Value (USD)",
    height=420,
    margin=dict(t=40, b=40, l=30, r=30)
)

st.plotly_chart(
    fig,
    width="stretch"
)

# ==================================================
# SENSITIVITY ANALYSIS
# ==================================================

st.divider()

st.header("4. Retention Sensitivity Analysis")

st.caption(
    "Evaluate how changes in incremental retention "
    "effectiveness influence estimated campaign value."
)

rates = [i / 100 for i in range(101)]

net_values = [
    estimated_true_positives * rate * customer_value
    - campaign_cost
    for rate in rates
]

sensitivity_fig = go.Figure()

sensitivity_fig.add_trace(
    go.Scatter(
        x=[rate * 100 for rate in rates],
        y=net_values,
        mode="lines",
        name="Estimated Net Value",
        line=dict(
            color="#60A5FA",
            width=4
        )
    )
)

sensitivity_fig.add_hline(
    y=0,
    line_dash="dash",
    line_color="#94A3B8"
)

if break_even_rate is not None and break_even_rate <= 1:

    sensitivity_fig.add_vline(
        x=break_even_rate * 100,
        line_dash="dash",
        line_color="#FBBF24",
        annotation_text=(
            f"Break-even: {break_even_rate:.2%}"
        )
    )

sensitivity_fig.add_trace(
    go.Scatter(
        x=[retention_rate * 100],
        y=[net_value],
        mode="markers",
        name="Current Scenario",
        marker=dict(
            size=14,
            color="#34D399" if net_value >= 0 else "#F87171"
        )
    )
)

sensitivity_fig.update_layout(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    xaxis_title="Incremental Retention Success Rate (%)",
    yaxis_title="Estimated Net Value (USD)",
    height=420,
    hovermode="x unified"
)

st.plotly_chart(
    sensitivity_fig,
    width="stretch"
)

# ==================================================
# STRATEGIC DECISION SUPPORT
# ==================================================

st.divider()

st.header("5. Strategic Decision Support")

if contacts == 0:

    st.warning(
        "The current budget is insufficient to contact "
        "any flagged records."
    )

elif net_value > 0:

    st.success(
        "The current scenario generates a positive "
        "estimated net value under the selected assumptions."
    )

elif net_value == 0:

    st.info(
        "The current scenario is at the estimated "
        "break-even point."
    )

else:

    st.error(
        "The current scenario generates a negative "
        "estimated net value under the selected assumptions."
    )

if break_even_rate is not None and break_even_rate > 1:

    st.warning(
        "Break-even cannot be achieved under the current "
        "cost and customer value assumptions, even at "
        "100% retention effectiveness."
    )

st.subheader("Recommended Management Actions")

st.markdown("""
- Review campaign budget and contact costs.
- Validate customer eligibility and remove duplicate records.
- Prioritize appropriate retention interventions.
- Conduct a randomized treatment and control pilot.
- Measure incremental retention and realized financial value.
- Monitor customer satisfaction, complaints, and opt-outs.
- Review fairness and compliance before operational use.
""")

# ==================================================
# EXPORT CAMPAIGN SCENARIO
# ==================================================

st.divider()

st.header("6. Export Campaign Scenario")

scenario = pd.DataFrame([{
    "Scenario": scenario_name,
    "CampaignBudget": budget,
    "CostPerContact": cost_per_contact,
    "RetentionSuccessRate": retention_rate,
    "ValuePerRetainedCustomer": customer_value,
    "FlaggedTestRecords": flagged_records,
    "PlannedContacts": contacts,
    "EstimatedTruePositives": estimated_true_positives,
    "ExpectedRetained": expected_retained,
    "CampaignCost": campaign_cost,
    "ExpectedBenefit": expected_benefit,
    "EstimatedNetValue": net_value,
    "EstimatedROI_Percent": roi,
    "BreakEvenRetentionRate": break_even_rate,
    "RemainingBudget": remaining_budget,
    "CoverageRate": coverage_rate
}])

st.dataframe(
    scenario,
    width="stretch",
    hide_index=True
)

st.download_button(
    label="Download Campaign Scenario (CSV)",
    data=scenario.to_csv(index=False),
    file_name="retention_campaign_scenario.csv",
    mime="text/csv",
    width="stretch"
)

# ==================================================
# MODEL LIMITATIONS
# ==================================================

st.divider()

with st.expander("Model Limitations & Responsible Use"):

    st.markdown("""
    - The dataset contains synthetic customer records.
    - Financial outcomes are hypothetical scenario estimates.
    - Model precision may differ across campaign populations.
    - Partial campaigns assume constant model precision.
    - Incremental retention effectiveness is assumed, not measured.
    - Churn predictions do not establish causal relationships.
    - Flagged records may contain repeated customer IDs.
    - Representative data and compliance review are required.
    - The simulator is not a production banking system.
    """)

st.divider()

st.caption(
    "Bank Customer Retention Analytics | Nguyen My San"
)

st.caption(
    "Independent hypothetical academic case study. "
    "Not affiliated with JPMorgan Chase."
)
