
from pathlib import Path
import sys
import json

import streamlit as st
import pandas as pd
import plotly.express as px

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Model Monitoring",
    page_icon="🏦",
    layout="wide"
)

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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

    st.markdown("**MONITORING CONFIGURATION**")
    st.write("Population Stability Index (PSI)")
    st.write("Drift threshold: 0.20")

    st.divider()

    st.markdown("**PROJECT INFORMATION**")
    st.caption("Independent academic case study")
    st.caption("Synthetic customer data")
    st.caption("Developed by Nguyen My San")

# ==================================================
# PAGE HEADER
# ==================================================

st.title("Model Monitoring & MLOps")

st.caption(
    "Data stability monitoring, feature drift detection, "
    "and model lifecycle management."
)

st.info(
    "Monitor changes in customer data distributions using "
    "the Population Stability Index (PSI) and identify "
    "features requiring further investigation."
)

# ==================================================
# LOAD MONITORING ARTIFACTS
# ==================================================

report_path = ROOT / "reports" / "monitoring_report.json"

baseline_path = ROOT / "artifacts" / "monitoring_baseline.json"

if not report_path.exists():
    st.error("Monitoring report was not found.")
    st.stop()

if not baseline_path.exists():
    st.error("Monitoring baseline was not found.")
    st.stop()

with open(report_path, "r") as file:
    monitoring_report = json.load(file)

with open(baseline_path, "r") as file:
    baseline = json.load(file)

PSI_THRESHOLD = 0.20

FEATURE_LABELS = {
    "CreditScore": "Credit Score",
    "Age": "Customer Age",
    "Tenure": "Years with Bank",
    "Balance": "Account Balance",
    "NumOfProducts": "Number of Banking Products",
    "HasCrCard": "Credit Card Ownership",
    "IsActiveMember": "Customer Activity",
    "EstimatedSalary": "Estimated Annual Salary",
    "Geography": "Geographic Distribution",
    "Gender": "Gender Distribution"
}

# ==================================================
# MONITORING TABLE
# ==================================================

def build_monitoring_table(report):

    rows = []

    for feature, result in report["feature_results"].items():

        if isinstance(result, dict):

            psi = result.get("psi")

            if psi is None:
                psi = result.get("PSI")

            if psi is None:
                raise ValueError(
                    f"PSI value missing for {feature}"
                )

        else:
            psi = result

        psi = float(psi)

        if psi >= PSI_THRESHOLD:
            status = "Drift Detected"

        elif psi >= 0.10:
            status = "Watch"

        else:
            status = "Stable"

        rows.append({
            "Feature": feature,
            "Feature Name": FEATURE_LABELS.get(
                feature, feature
            ),
            "PSI": psi,
            "Status": status
        })

    return pd.DataFrame(rows)


try:

    monitoring_df = build_monitoring_table(
        monitoring_report
    )

except (KeyError, ValueError, TypeError) as error:

    st.error(f"Unable to read monitoring results: {error}")
    st.stop()

if monitoring_df.empty:
    st.warning("No feature monitoring results are available.")
    st.stop()

total_features = len(monitoring_df)

drift_count = int(
    (monitoring_df["Status"] == "Drift Detected").sum()
)

watch_count = int(
    (monitoring_df["Status"] == "Watch").sum()
)

stable_count = int(
    (monitoring_df["Status"] == "Stable").sum()
)

max_psi = monitoring_df["PSI"].max()

# ==================================================
# MONITORING OVERVIEW
# ==================================================

st.header("1. Monitoring Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Monitored Features",
    total_features
)

c2.metric(
    "Stable Features",
    stable_count
)

c3.metric(
    "Drifted Features",
    drift_count
)

c4.metric(
    "Maximum PSI",
    f"{max_psi:.6f}"
)

c5, c6, c7, c8 = st.columns(4)

c5.metric(
    "Reference Records",
    "99,011"
)

c6.metric(
    "Monitored Records",
    "32,660"
)

c7.metric(
    "PSI Alert Threshold",
    "0.20"
)

c8.metric(
    "Monitoring Status",
    "Stable" if drift_count == 0 and watch_count == 0
    else "Review Required"
)

st.caption(
    "Reference data: training dataset. "
    "Monitored data: validation dataset. "
    "These results represent an offline monitoring demonstration."
)

if drift_count > 0:

    st.error(
        "Data drift has been detected. Investigate affected "
        "features before further operational use."
    )

elif watch_count > 0:

    st.warning(
        "Some features show moderate distribution changes. "
        "Continue monitoring and investigate potential causes."
    )

else:

    st.success(
        "No significant feature drift was detected in "
        "the monitored validation dataset."
    )

# ==================================================
# FEATURE STABILITY ANALYSIS
# ==================================================

st.divider()

st.header("2. Feature Stability Analysis")

st.caption(
    "Population Stability Index measures distribution "
    "differences between reference and monitored data."
)

chart_df = monitoring_df.sort_values(
    "PSI",
    ascending=True
)

fig = px.bar(
    chart_df,
    x="PSI",
    y="Feature Name",
    orientation="h",
    color="Status",
    color_discrete_map={
        "Stable": "#34D399",
        "Watch": "#FBBF24",
        "Drift Detected": "#F87171"
    },
    text="PSI"
)

fig.update_traces(
    texttemplate="%{text:.6f}",
    textposition="outside",
    cliponaxis=False
)

fig.update_layout(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    xaxis_title="Population Stability Index (PSI)",
    yaxis_title=None,
    height=500,
    margin=dict(l=30, r=80, t=30, b=30)
)

st.plotly_chart(
    fig,
    width="stretch"
)

st.caption(
    "The chart uses an automatic axis scale to make "
    "small PSI values visible."
)

display_df = monitoring_df[
    ["Feature Name", "PSI", "Status"]
].sort_values(
    "PSI",
    ascending=False
)

st.dataframe(
    display_df,
    width="stretch",
    hide_index=True,
    column_config={
        "PSI": st.column_config.NumberColumn(
            "PSI",
            format="%.6f"
        )
    }
)

# ==================================================
# PSI INTERPRETATION
# ==================================================

st.subheader("PSI Interpretation")

left, middle, right = st.columns(3)

with left:

    st.success("STABLE — PSI < 0.10")

    st.write(
        "No substantial distribution change. "
        "Continue routine monitoring."
    )

with middle:

    st.warning("WATCH — PSI 0.10 to < 0.20")

    st.write(
        "Moderate distribution change. "
        "Review data quality and customer segments."
    )

with right:

    st.error("DRIFT DETECTED — PSI ≥ 0.20")

    st.write(
        "Significant distribution change. "
        "Investigate and reassess model performance."
    )

st.caption(
    "PSI thresholds are monitoring heuristics, "
    "not universal statistical significance tests."
)

# ==================================================
# INTERACTIVE DRIFT SIMULATION
# ==================================================

st.divider()

st.header("3. Interactive Data Drift Simulation")

st.caption(
    "Simulate a distribution shift in customer age "
    "and evaluate the monitoring system response."
)

st.info(
    "This controlled experiment modifies a temporary copy "
    "of the validation dataset. Original data and saved "
    "monitoring artifacts remain unchanged."
)

age_shift = st.slider(
    "Simulated Customer Age Shift (Years)",
    min_value=0,
    max_value=40,
    value=25,
    step=1
)

@st.cache_data
def load_validation_data():

    from src.preprocess import load_data, split_data

    dataset = load_data()

    train, validation, test = split_data(dataset)

    return validation


if st.button(
    "Run Data Drift Simulation",
    type="primary",
    width="stretch"
):

    try:

        from src.monitor_model import monitor

        with st.spinner(
            "Running feature stability analysis..."
        ):

            validation = load_validation_data()

            shifted = validation.copy()

            shifted["Age"] = (
                shifted["Age"] + age_shift
            )

            simulated_report = monitor(
                baseline,
                shifted
            )

            simulated_df = build_monitoring_table(
                simulated_report
            )

            st.session_state["drift_simulation"] = {
                "shift": age_shift,
                "results": simulated_df
            }

    except Exception as error:

        st.session_state.pop(
            "drift_simulation", None
        )

        st.error(
            f"Simulation could not be completed: {error}"
        )

# ==================================================
# SIMULATION RESULTS
# ==================================================

if "drift_simulation" in st.session_state:

    simulation = st.session_state[
        "drift_simulation"
    ]

    simulated_df = simulation["results"]

    simulated_shift = simulation["shift"]

    st.subheader("Simulation Results")

    if simulated_shift != age_shift:

        st.caption(
            "Results below are from the last completed "
            "simulation. Run again to apply the new shift."
        )

    simulated_drift_count = int(
        (
            simulated_df["Status"] == "Drift Detected"
        ).sum()
    )

    original_age_psi = float(
        monitoring_df.loc[
            monitoring_df["Feature"] == "Age",
            "PSI"
        ].iloc[0]
    )

    simulated_age_psi = float(
        simulated_df.loc[
            simulated_df["Feature"] == "Age",
            "PSI"
        ].iloc[0]
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "Applied Age Shift",
        f"+{simulated_shift} years"
    )

    b.metric(
        "Original Age PSI",
        f"{original_age_psi:.6f}"
    )

    c.metric(
        "Simulated Age PSI",
        f"{simulated_age_psi:.6f}"
    )

    d.metric(
        "Drifted Features",
        simulated_drift_count
    )

    if simulated_drift_count > 0:

        st.error(
            "DRIFT ALERT — Significant distribution "
            "change detected in the simulated dataset."
        )

    else:

        st.success(
            "No feature exceeded the configured "
            "drift threshold."
        )

    comparison = monitoring_df[
        ["Feature", "Feature Name", "PSI"]
    ].rename(
        columns={"PSI": "Original PSI"}
    ).merge(
        simulated_df[
            ["Feature", "PSI", "Status"]
        ].rename(
            columns={"PSI": "Simulated PSI"}
        ),
        on="Feature"
    )

    comparison_chart = px.bar(
        comparison,
        x="Feature Name",
        y=["Original PSI", "Simulated PSI"],
        barmode="group",
        color_discrete_sequence=[
            "#60A5FA",
            "#F87171"
        ]
    )

    comparison_chart.add_hline(
        y=PSI_THRESHOLD,
        line_dash="dash",
        line_color="#FBBF24",
        annotation_text="Drift Threshold: 0.20"
    )

    comparison_chart.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis_title="Monitored Feature",
        yaxis_title="Population Stability Index",
        legend_title=None,
        height=480
    )

    st.plotly_chart(
        comparison_chart,
        width="stretch"
    )

    st.dataframe(
        comparison.drop(columns=["Feature"]),
        width="stretch",
        hide_index=True
    )

    st.download_button(
        label="Download Drift Simulation Results (CSV)",
        data=comparison.to_csv(index=False),
        file_name="drift_simulation_results.csv",
        mime="text/csv",
        width="stretch"
    )

# ==================================================
# MODEL LIFECYCLE MANAGEMENT
# ==================================================

st.divider()

st.header("4. Model Lifecycle Management")

st.caption(
    "Recommended monitoring and governance workflow "
    "for responsible model maintenance."
)

a, b, c, d = st.columns(4)

with a:

    st.markdown("### 01. Monitor")

    st.write(
        "Track incoming feature distributions "
        "against the reference baseline."
    )

with b:

    st.markdown("### 02. Investigate")

    st.write(
        "Review data quality, customer population "
        "changes, and affected features."
    )

with c:

    st.markdown("### 03. Evaluate")

    st.write(
        "Reassess predictive performance, calibration, "
        "fairness, and business outcomes."
    )

with d:

    st.markdown("### 04. Update")

    st.write(
        "Retrain when justified, validate the candidate "
        "model, and approve deployment."
    )

st.subheader("Monitoring Response Plan")

response_plan = pd.DataFrame({
    "Monitoring Signal": [
        "Stable feature distributions",
        "Moderate distribution change",
        "Significant feature drift",
        "Predictive performance degradation",
        "Approved model update"
    ],
    "Recommended Action": [
        "Continue routine monitoring",
        "Review data quality and segment changes",
        "Investigate affected features",
        "Evaluate retraining and recalibration",
        "Validate, version, and deploy with approval"
    ]
})

st.dataframe(
    response_plan,
    width="stretch",
    hide_index=True
)

# ==================================================
# TECHNICAL ARTIFACTS
# ==================================================

st.divider()

st.header("5. Technical Artifacts")

artifact_files = [
    (
        "Logistic Regression Pipeline",
        ROOT / "artifacts" /
        "logistic_regression_pipeline.joblib"
    ),
    (
        "Random Forest Pipeline",
        ROOT / "artifacts" /
        "random_forest_pipeline.joblib"
    ),
    (
        "Monitoring Baseline",
        baseline_path
    ),
    (
        "Monitoring Report",
        report_path
    ),
    (
        "Final Test Metrics",
        ROOT / "reports" /
        "final_test_metrics.csv"
    ),
    (
        "FastAPI Application",
        ROOT / "api" / "main.py"
    ),
    (
        "Docker Configuration",
        ROOT / "Dockerfile"
    )
]

artifact_df = pd.DataFrame([
    {
        "Artifact": name,
        "Status": "Available" if path.exists()
        else "Missing"
    }
    for name, path in artifact_files
])

st.dataframe(
    artifact_df,
    width="stretch",
    hide_index=True
)

st.caption(
    "Artifact availability checks confirm file existence, "
    "not runtime health or production readiness."
)

# ==================================================
# EXPORT MONITORING REPORT
# ==================================================

st.divider()

st.header("6. Export Monitoring Results")

left, right = st.columns(2)

with left:

    st.download_button(
        label="Download Monitoring Results (CSV)",
        data=monitoring_df.to_csv(index=False),
        file_name="feature_monitoring_results.csv",
        mime="text/csv",
        width="stretch"
    )

with right:

    st.download_button(
        label="Download Monitoring Report (JSON)",
        data=json.dumps(
            monitoring_report,
            indent=4
        ),
        file_name="monitoring_report.json",
        mime="application/json",
        width="stretch"
    )

# ==================================================
# LIMITATIONS
# ==================================================

st.divider()

with st.expander(
    "Monitoring Limitations & Responsible Use"
):

    st.markdown("""
    - Monitoring is based on synthetic customer data.
    - The reference population is the training dataset.
    - The monitored population is the validation dataset.
    - PSI measures feature distribution changes.
    - Stable PSI does not guarantee stable model performance.
    - Data drift does not automatically justify retraining.
    - Concept drift requires additional outcome-based evaluation.
    - Simulated age shifts are controlled experiments.
    - This application does not provide continuous production monitoring.
    - Operational deployment requires authorized representative data.
    """)

st.divider()

st.caption(
    "Bank Customer Retention Analytics | Nguyen My San"
)

st.caption(
    "Independent hypothetical academic case study. "
    "Not affiliated with JPMorgan Chase."
)
