
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from sklearn.utils.validation import check_is_fitted


st.set_page_config(
    page_title="Batch Customer Prediction",
    page_icon="🏦",
    layout="wide"
)

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    ROOT / "artifacts" / "random_forest_pipeline.joblib"
)

THRESHOLD = 0.30
HIGH_RISK_THRESHOLD = 0.70

GEOGRAPHIES = ["France", "Germany", "Spain"]

FEATURES = [
    "CreditScore",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
    "Geography",
    "Gender"
]

REQUIRED_COLUMNS = [
    col for col in FEATURES if col != "Geography"
]

NUMERIC_COLUMNS = [
    col for col in REQUIRED_COLUMNS if col != "Gender"
]

RISK_COLORS = {
    "High": "#F87171",
    "Medium": "#FBBF24",
    "Low": "#34D399"
}

ACTIONS = {
    "High": "Priority personalized outreach",
    "Medium": "Targeted engagement and account review",
    "Low": "Standard engagement"
}


# --------------------------------------------------
# Load trained model
# --------------------------------------------------

@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    check_is_fitted(model)
    return model


try:
    model = load_model()

except Exception as error:
    st.error(f"Unable to load trained model: {error}")
    st.stop()


# --------------------------------------------------
# Sidebar
# --------------------------------------------------

with st.sidebar:

    st.header("🏦 Retention Analytics")

    st.caption("Banking Decision Support Platform")

    st.divider()

    st.markdown("**MODEL CONFIGURATION**")

    st.write("Random Forest Classifier")

    st.write(f"Decision threshold: {THRESHOLD:.2f}")

    st.success("Trained model loaded")

    st.divider()

    st.markdown("**PROJECT INFORMATION**")

    st.caption("Independent academic case study")

    st.caption("Synthetic customer data")

    st.caption("Developed by Nguyen My San")


# --------------------------------------------------
# Page introduction
# --------------------------------------------------

st.title("Batch Customer Prediction")

st.caption(
    "Portfolio-level churn risk assessment and "
    "retention outreach prioritization."
)

st.info(
    "Upload a CSV file containing customer profiles "
    "to generate churn risk scores, risk classifications, "
    "and recommended retention actions."
)


# --------------------------------------------------
# CSV template
# --------------------------------------------------

st.header("1. Upload Customer Data")

sample = pd.DataFrame({
    "CustomerId": [1001, 1002, 1003],
    "CreditScore": [650, 720, 580],
    "Age": [45, 29, 58],
    "Tenure": [5, 3, 8],
    "Balance": [120000, 25000, 180000],
    "NumOfProducts": [1, 2, 3],
    "HasCrCard": [1, 1, 0],
    "IsActiveMember": [0, 1, 0],
    "EstimatedSalary": [75000, 65000, 95000],
    "Gender": ["Female", "Male", "Female"]
})

st.download_button(
    label="Download Sample CSV Template",
    data=sample.to_csv(index=False),
    file_name="customer_prediction_template.csv",
    mime="text/csv"
)

with st.expander("Required CSV Columns"):

    st.dataframe(
        pd.DataFrame({
            "Column": REQUIRED_COLUMNS,
            "Description": [
                "Customer credit score",
                "Customer age",
                "Years with bank",
                "Account balance",
                "Number of banking products",
                "Has credit card: 0 or 1",
                "Active customer: 0 or 1",
                "Estimated annual salary",
                "Female or Male"
            ]
        }),
        hide_index=True,
        width="stretch"
    )

    st.caption(
        "CustomerId is optional. Geography is not required "
        "because the application averages model scores "
        "across the three training geography categories."
    )


uploaded_file = st.file_uploader(
    "Upload customer CSV",
    type=["csv"]
)


# --------------------------------------------------
# Data validation
# --------------------------------------------------

def validate_data(data):

    errors = []

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in data.columns
    ]

    if missing:
        return data, [
            f"Missing required columns: {', '.join(missing)}"
        ]

    data = data.copy()

    for col in NUMERIC_COLUMNS:

        data[col] = pd.to_numeric(
            data[col],
            errors="coerce"
        )

        if not np.isfinite(data[col]).all():
            errors.append(
                f"{col} contains missing or invalid numeric values."
            )

    data["Gender"] = (
        data["Gender"]
        .astype(str)
        .str.strip()
        .str.title()
    )

    if not data["Gender"].isin(["Female", "Male"]).all():
        errors.append("Gender must be Female or Male.")

    ranges = {
        "CreditScore": (300, 850),
        "Age": (18, 100),
        "Tenure": (0, 10),
        "Balance": (0, float("inf")),
        "NumOfProducts": (1, 4),
        "EstimatedSalary": (0, float("inf"))
    }

    for col, (minimum, maximum) in ranges.items():

        if not data[col].between(minimum, maximum).all():

            errors.append(
                f"{col} must be between "
                f"{minimum} and {maximum}."
            )

    for col in ["HasCrCard", "IsActiveMember"]:

        if not data[col].isin([0, 1]).all():
            errors.append(f"{col} must be 0 or 1.")

    for col in [
        "CreditScore",
        "Tenure",
        "NumOfProducts"
    ]:

        if not (data[col] % 1 == 0).all():
            errors.append(f"{col} must contain whole numbers.")

    return data, errors


# --------------------------------------------------
# Batch prediction
# --------------------------------------------------

def predict_batch(data):

    scores = []

    positive_index = list(model.classes_).index(1)

    for geography in GEOGRAPHIES:

        model_input = data.copy()

        model_input["Geography"] = geography

        probabilities = model.predict_proba(
            model_input[FEATURES]
        )[:, positive_index]

        scores.append(probabilities)

    risk_scores = np.mean(scores, axis=0)

    output_columns = REQUIRED_COLUMNS.copy()

    if "CustomerId" in data.columns:
        output_columns.insert(0, "CustomerId")

    results = data[output_columns].copy()

    results["ChurnRiskScore"] = risk_scores

    results["PredictedChurn"] = (
        risk_scores >= THRESHOLD
    ).astype(int)

    results["RiskLevel"] = np.select(
        [
            risk_scores >= HIGH_RISK_THRESHOLD,
            risk_scores >= THRESHOLD
        ],
        ["High", "Medium"],
        default="Low"
    )

    results["RecommendedAction"] = (
        results["RiskLevel"].map(ACTIONS)
    )

    results["DecisionThreshold"] = THRESHOLD

    results["ScoringMethod"] = (
        "Equal-weight geographic score averaging"
    )

    results = results.sort_values(
        "ChurnRiskScore",
        ascending=False
    ).reset_index(drop=True)

    return results


# --------------------------------------------------
# Process uploaded data
# --------------------------------------------------

if uploaded_file is not None:

    try:

        data = pd.read_csv(uploaded_file)

    except Exception as error:

        st.error(f"Unable to read CSV: {error}")
        st.stop()

    if data.empty:

        st.error("The uploaded CSV contains no records.")
        st.stop()

    if len(data) > 50000:

        st.error(
            "Please upload no more than "
            "50,000 records per batch."
        )
        st.stop()

    data, errors = validate_data(data)

    if errors:

        for error in errors:
            st.error(error)

        st.stop()

    st.success(
        f"Data validation successful: "
        f"{len(data):,} records."
    )

    if "CustomerId" in data.columns:

        repeated = data["CustomerId"].duplicated().sum()

        if repeated:

            st.warning(
                f"{repeated:,} repeated CustomerId entries "
                "detected. Review duplicates before outreach."
            )

    st.subheader("Customer Data Preview")

    st.dataframe(
        data.head(10),
        hide_index=True,
        width="stretch"
    )

    st.caption(
        "Only synthetic or authorized data should be uploaded. "
        "Predictions are generated at the record level."
    )

    # Preserve results while changing dashboard filters

    file_key = uploaded_file.getvalue()

    if st.session_state.get("batch_file_key") != file_key:

        st.session_state["batch_file_key"] = file_key

        st.session_state.pop("batch_results", None)

    if st.button(
        "Run Batch Prediction",
        type="primary",
        width="stretch"
    ):

        try:

            with st.spinner(
                "Analyzing customer churn risk..."
            ):

                st.session_state["batch_results"] = (
                    predict_batch(data)
                )

        except Exception as error:

            st.session_state.pop("batch_results", None)

            st.error(f"Prediction failed: {error}")


    # ----------------------------------------------
    # Prediction dashboard
    # ----------------------------------------------

    if "batch_results" in st.session_state:

        results = st.session_state["batch_results"]

        st.divider()

        st.header("2. Batch Risk Assessment")

        total = len(results)

        high = int(
            (results["RiskLevel"] == "High").sum()
        )

        medium = int(
            (results["RiskLevel"] == "Medium").sum()
        )

        low = int(
            (results["RiskLevel"] == "Low").sum()
        )

        flagged = int(results["PredictedChurn"].sum())

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Records",
            f"{total:,}",
            border=True
        )

        col2.metric(
            "High Risk",
            f"{high:,}",
            border=True
        )

        col3.metric(
            "Medium Risk",
            f"{medium:,}",
            border=True
        )

        col4.metric(
            "Low Risk",
            f"{low:,}",
            border=True
        )

        col5, col6, col7 = st.columns(3)

        col5.metric(
            "Flagged for Outreach",
            f"{flagged:,}",
            border=True
        )

        col6.metric(
            "Flagged Record Rate",
            f"{flagged / total:.2%}",
            border=True
        )

        col7.metric(
            "Average Risk Score",
            f"{results['ChurnRiskScore'].mean():.2%}",
            border=True
        )

        st.caption(
            "Risk scores are equal-weight averages across "
            "the three training geography categories. "
            "This scoring method has not been independently "
            "validated. Flagged record rate is not an "
            "observed churn rate."
        )

        # ------------------------------------------
        # Interactive charts
        # ------------------------------------------

        risk_distribution = pd.DataFrame({
            "Risk Level": ["High", "Medium", "Low"],
            "Records": [high, medium, low]
        })

        chart1, chart2 = st.columns(2)

        with chart1:

            fig = px.pie(
                risk_distribution,
                names="Risk Level",
                values="Records",
                hole=0.55,
                title="Customer Risk Distribution",
                color="Risk Level",
                color_discrete_map=RISK_COLORS
            )

            fig.update_traces(
                textinfo="percent+label"
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

        with chart2:

            fig = px.histogram(
                results,
                x="ChurnRiskScore",
                color="RiskLevel",
                nbins=20,
                title="Churn Risk Score Distribution",
                color_discrete_map=RISK_COLORS,
                labels={
                    "ChurnRiskScore": "Churn Risk Score",
                    "RiskLevel": "Risk Level"
                }
            )

            fig.add_vline(
                x=THRESHOLD,
                line_dash="dash",
                line_color="white",
                annotation_text="Threshold 0.30"
            )

            fig.update_xaxes(
                tickformat=".0%",
                range=[0, 1]
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

        # ------------------------------------------
        # Retention prioritization
        # ------------------------------------------

        st.divider()

        st.header("3. Retention Priority List")

        st.caption(
            "Review customer records ranked by "
            "predicted churn risk."
        )

        selected_risks = st.multiselect(
            "Filter by Risk Level",
            options=["High", "Medium", "Low"],
            default=["High", "Medium", "Low"]
        )

        flagged_only = st.checkbox(
            "Show only records flagged for outreach"
        )

        filtered = results[
            results["RiskLevel"].isin(selected_risks)
        ].copy()

        if flagged_only:

            filtered = filtered[
                filtered["PredictedChurn"] == 1
            ]

        st.write(
            f"Showing {len(filtered):,} "
            f"of {total:,} records."
        )

        display_columns = [
            "CustomerId",
            "ChurnRiskScore",
            "RiskLevel",
            "RecommendedAction",
            "PredictedChurn",
            "Age",
            "CreditScore",
            "Balance",
            "NumOfProducts",
            "IsActiveMember"
        ]

        display_columns = [
            col for col in display_columns
            if col in filtered.columns
        ]

        display = filtered[display_columns].copy()

        display["ChurnRiskScore"] = (
            display["ChurnRiskScore"]
            .map(lambda value: f"{value:.2%}")
        )

        st.dataframe(
            display,
            hide_index=True,
            width="stretch",
            height=420
        )

        # ------------------------------------------
        # Export results
        # ------------------------------------------

        st.header("4. Export Prediction Results")

        download1, download2 = st.columns(2)

        with download1:

            st.download_button(
                label="Download All Predictions",
                data=results.to_csv(index=False),
                file_name="batch_customer_predictions.csv",
                mime="text/csv",
                width="stretch"
            )

        with download2:

            st.download_button(
                label="Download Filtered Priority List",
                data=filtered.to_csv(index=False),
                file_name="retention_priority_list.csv",
                mime="text/csv",
                width="stretch"
            )

        st.warning(
            "These results support exploratory prioritization "
            "only. Confirm customer eligibility, duplicate "
            "records, contact preferences, fairness, and "
            "compliance requirements before any outreach."
        )


# --------------------------------------------------
# Responsible use
# --------------------------------------------------

st.divider()

with st.expander("Model Limitations & Responsible Use"):

    st.markdown("""
- The model was trained using synthetic customer data.
- Risk scores are not guaranteed to be calibrated probabilities.
- Geographic score averaging has not been independently validated.
- Predictions are generated at the record level.
- Repeated customer IDs require review before outreach.
- Churn risk does not establish the causal effect of retention offers.
- Representative data and fairness review are required before operational deployment.
    """)

st.caption(
    "Bank Customer Retention Analytics | Nguyen My San"
)

st.caption(
    "Independent hypothetical academic case study. "
    "Not affiliated with JPMorgan Chase."
)
