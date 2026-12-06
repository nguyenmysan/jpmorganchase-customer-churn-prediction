
from pathlib import Path

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.utils.validation import check_is_fitted


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Customer Risk Prediction",
    page_icon="🏦",
    layout="wide",
)

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "artifacts" / "random_forest_pipeline.joblib"

THRESHOLD = 0.30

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
    "Gender",
]


# =========================================================
# MODEL LOADING
# =========================================================

@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    check_is_fitted(model)
    return model


try:
    model = load_model()
except Exception as exc:
    st.error(f"Unable to load the trained model: {exc}")
    st.stop()


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:
    st.markdown("## 🏦 Retention Analytics")
    st.caption("Banking Decision Support Platform")

    st.divider()

    st.markdown("**MODEL CONFIGURATION**")
    st.write("Random Forest Classifier")
    st.write("Decision threshold: 0.30")
    st.success("Trained model loaded")

    st.divider()

    st.markdown("**PROJECT INFORMATION**")
    st.caption("Independent academic case study")
    st.caption("Synthetic customer data")
    st.caption("Developed by Nguyen My San")


# =========================================================
# PAGE HEADER
# =========================================================

st.title("Customer Risk Prediction")

st.caption(
    "Individual customer churn assessment and "
    "risk-based retention recommendations."
)

st.info(
    "Enter customer characteristics to generate "
    "a churn risk score using the trained "
    "Random Forest model."
)


# =========================================================
# CUSTOMER INPUT FORM
# =========================================================

st.header("Customer Profile")

with st.form("customer_prediction_form"):

    col1, col2, col3 = st.columns(3)

    with col1:

        st.subheader("Customer Information")

        gender = st.selectbox(
            "Gender",
            ["Female", "Male"],
        )

        age = st.number_input(
            "Age",
            min_value=18,
            max_value=100,
            value=45,
        )

        tenure = st.slider(
            "Years with Bank",
            min_value=0,
            max_value=10,
            value=5,
        )

    with col2:

        st.subheader("Financial Profile")

        credit_score = st.number_input(
            "Credit Score",
            min_value=300,
            max_value=850,
            value=650,
        )

        balance = st.number_input(
            "Account Balance ($)",
            min_value=0.0,
            value=120000.0,
            step=1000.0,
        )

        estimated_salary = st.number_input(
            "Estimated Annual Salary ($)",
            min_value=0.0,
            value=75000.0,
            step=1000.0,
        )

    with col3:

        st.subheader("Banking Relationship")

        num_products = st.selectbox(
            "Number of Banking Products",
            [1, 2, 3, 4],
        )

        has_credit_card = st.selectbox(
            "Has Credit Card",
            ["Yes", "No"],
        )

        active_member = st.selectbox(
            "Active Customer",
            ["Yes", "No"],
            index=1,
        )

    submitted = st.form_submit_button(
        "Analyze Customer Risk",
        type="primary",
        width="stretch",
    )


st.caption(
    "Geography is not required as a user input. "
    "The application averages model scores across "
    "the three geographic categories in the training dataset."
)


# =========================================================
# RISK CLASSIFICATION
# =========================================================

def classify_risk(score):

    if score >= 0.70:
        return (
            "High",
            "#F87171",
            "Priority Outreach",
            "Prioritize personalized outreach, "
            "investigate service issues, and review "
            "eligible retention offers.",
        )

    if score >= THRESHOLD:
        return (
            "Medium",
            "#FBBF24",
            "Targeted Engagement",
            "Provide relevant product education, "
            "targeted communication, and account reviews.",
        )

    return (
        "Low",
        "#34D399",
        "Standard Engagement",
        "Maintain service quality, standard engagement, "
        "and customer satisfaction monitoring.",
    )


# =========================================================
# PREDICTION
# =========================================================

RESULT_KEY = "customer_risk_result_averaged"

if submitted:

    customer_profile = {
        "CreditScore": credit_score,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": num_products,
        "HasCrCard": int(has_credit_card == "Yes"),
        "IsActiveMember": int(active_member == "Yes"),
        "EstimatedSalary": estimated_salary,
        "Gender": gender,
    }

    # Create three model inputs using the geographic
    # categories available in the original training data.

    prediction_data = pd.DataFrame(
        [
            {
                **customer_profile,
                "Geography": geography,
            }
            for geography in GEOGRAPHIES
        ]
    )[FEATURES]

    try:

        positive_index = list(model.classes_).index(1)

        geographic_scores = model.predict_proba(
            prediction_data
        )[:, positive_index]

        # Equal-weight average across geographic categories.

        score = float(geographic_scores.mean())

        prediction = int(score >= THRESHOLD)

        risk, color, strategy, action = classify_risk(score)

        st.session_state[RESULT_KEY] = {
            "customer": pd.DataFrame([customer_profile]),
            "score": score,
            "prediction": prediction,
            "risk": risk,
            "color": color,
            "strategy": strategy,
            "action": action,
        }

    except Exception as exc:

        st.session_state.pop(RESULT_KEY, None)

        st.error(f"Prediction failed: {exc}")


# =========================================================
# PREDICTION RESULTS
# =========================================================

if RESULT_KEY in st.session_state:

    result = st.session_state[RESULT_KEY]

    score = result["score"]
    prediction = result["prediction"]
    risk = result["risk"]
    color = result["color"]
    strategy = result["strategy"]
    action = result["action"]

    st.divider()

    st.header("Customer Risk Assessment")

    k1, k2, k3, k4 = st.columns(4)

    k1.metric(
        "Churn Risk Score",
        f"{score:.2%}",
    )

    k2.metric(
        "Risk Classification",
        f"{risk} Risk",
    )

    k3.metric(
        "Outreach Flag",
        "Flagged" if prediction else "Not Flagged",
    )

    k4.metric(
        "Decision Threshold",
        f"{THRESHOLD:.2f}",
    )

    st.caption(
        "The displayed risk score is an equal-weight average "
        "across the three geographic categories. "
        "This scoring method has not been independently validated."
    )

    chart_col, action_col = st.columns([1.2, 1])

    with chart_col:

        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=score * 100,
                number={
                    "suffix": "%",
                    "valueformat": ".2f",
                    "font": {"size": 45},
                },
                title={
                    "text": "Customer Churn Risk"
                },
                gauge={
                    "axis": {
                        "range": [0, 100]
                    },
                    "bar": {
                        "color": color
                    },
                    "bgcolor": "#192B3E",
                    "borderwidth": 0,
                    "steps": [
                        {
                            "range": [0, 30],
                            "color": "rgba(52,211,153,0.25)",
                        },
                        {
                            "range": [30, 70],
                            "color": "rgba(251,191,36,0.25)",
                        },
                        {
                            "range": [70, 100],
                            "color": "rgba(248,113,113,0.25)",
                        },
                    ],
                    "threshold": {
                        "line": {
                            "color": "#FFFFFF",
                            "width": 3,
                        },
                        "thickness": 0.8,
                        "value": THRESHOLD * 100,
                    },
                },
            )
        )

        gauge.update_layout(
            height=350,
            paper_bgcolor="rgba(0,0,0,0)",
            font={
                "color": "#E2E8F0"
            },
            margin=dict(
                l=30,
                r=30,
                t=60,
                b=20,
            ),
        )

        st.plotly_chart(
            gauge,
            width="stretch",
            config={
                "displayModeBar": False
            },
        )

    with action_col:

        st.subheader("Recommended Retention Action")

        if risk == "High":

            st.error(
                "HIGH RISK — Priority Outreach"
            )

        elif risk == "Medium":

            st.warning(
                "MEDIUM RISK — Targeted Engagement"
            )

        else:

            st.success(
                "LOW RISK — Standard Engagement"
            )

        st.markdown(f"### {strategy}")

        st.write(action)

        st.caption(
            "Confirm customer eligibility, contact preferences, "
            "and applicable compliance requirements before outreach."
        )


    # =====================================================
    # CUSTOMER SUMMARY AND CSV EXPORT
    # =====================================================

    st.divider()

    st.subheader("Prediction Summary")

    output = result["customer"].copy()

    output["ChurnRiskScore"] = score
    output["PredictedChurn"] = prediction
    output["RiskLevel"] = risk
    output["DecisionThreshold"] = THRESHOLD
    output["RetentionStrategy"] = strategy
    output["RecommendedAction"] = action

    output["ScoringMethod"] = (
        "Equal-weight geographic score averaging"
    )

    st.dataframe(
        output,
        width="stretch",
        hide_index=True,
    )

    st.download_button(
        label="Download Prediction Results (CSV)",
        data=output.to_csv(index=False).encode("utf-8"),
        file_name="customer_risk_prediction.csv",
        mime="text/csv",
        width="stretch",
    )


# =========================================================
# RESPONSIBLE USE
# =========================================================

st.divider()

with st.expander("Model Limitations & Responsible Use"):

    st.markdown(
        """
        - The model was trained using synthetic customer data.
        - Geography is excluded from the user interface but remains
          an internal feature of the trained model.
        - Predictions average model scores across France, Germany,
          and Spain with equal weights.
        - The averaged scoring method has not been independently
          validated and does not establish performance for U.S.
          customers.
        - The original held-out test metrics apply to the original
          model scoring method, not this averaged scoring method.
        - Model scores are not guaranteed to be calibrated probabilities.
        - Predictions do not establish causal relationships.
        - Risk scores do not measure the effectiveness of retention offers.
        - Customer characteristics require appropriate fairness
          and compliance review.
        - Operational deployment requires validation on authorized
          representative data.
        """
    )

st.divider()

st.caption(
    "Bank Customer Retention Analytics | Nguyen My San"
)

st.caption(
    "Independent hypothetical academic case study. "
    "Not affiliated with JPMorgan Chase."
)
