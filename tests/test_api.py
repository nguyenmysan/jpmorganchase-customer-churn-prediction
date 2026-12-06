from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)

CUSTOMER = {
    "CreditScore": 650,
    "Geography": "France",
    "Gender": "Female",
    "Age": 42,
    "Tenure": 5,
    "Balance": 125000,
    "NumOfProducts": 2,
    "HasCrCard": 1,
    "IsActiveMember": 1,
    "EstimatedSalary": 85000,
}


# ==================================================
# 1. API Availability and Model Health
# ==================================================

def test_root():
    response = client.get("/")
    assert response.status_code == 200


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


# ==================================================
# 2. Successful Customer Prediction
# ==================================================

def test_predict_success():
    response = client.post("/predict", json=CUSTOMER)
    assert response.status_code == 200

    result = response.json()

    assert 0 <= result["churn_probability"] <= 1
    assert result["predicted_churn"] in (0, 1)
    assert result["threshold"] == 0.30
    assert result["risk_level"] in ("Low", "Medium", "High")


# ==================================================
# 3. Existing Input Validation Tests
# ==================================================

def test_predict_missing_field():
    customer = CUSTOMER.copy()
    del customer["CreditScore"]

    response = client.post("/predict", json=customer)
    assert response.status_code == 422


def test_predict_invalid_age():
    customer = CUSTOMER.copy()
    customer["Age"] = -5

    response = client.post("/predict", json=customer)
    assert response.status_code == 422


def test_predict_invalid_credit_card():
    customer = CUSTOMER.copy()
    customer["HasCrCard"] = 3

    response = client.post("/predict", json=customer)
    assert response.status_code == 422


# ==================================================
# 4. Independent Peer Feedback Regression Tests
# ==================================================

def test_predict_age_above_maximum():
    customer = CUSTOMER.copy()
    customer["Age"] = 999

    response = client.post("/predict", json=customer)

    assert response.status_code == 422
    assert any(
        error["loc"][-1] == "Age"
        for error in response.json()["detail"]
    )


def test_predict_credit_score_above_maximum():
    customer = CUSTOMER.copy()
    customer["CreditScore"] = 99999

    response = client.post("/predict", json=customer)

    assert response.status_code == 422
    assert any(
        error["loc"][-1] == "CreditScore"
        for error in response.json()["detail"]
    )


def test_predict_invalid_geography():
    customer = CUSTOMER.copy()
    customer["Geography"] = "Mars"

    response = client.post("/predict", json=customer)

    assert response.status_code == 422
    assert any(
        error["loc"][-1] == "Geography"
        for error in response.json()["detail"]
    )


# ==================================================
# 5. Additional Input Validation Tests
# ==================================================

def test_predict_invalid_gender():
    customer = CUSTOMER.copy()
    customer["Gender"] = "Unknown"

    response = client.post("/predict", json=customer)

    assert response.status_code == 422
    assert any(
        error["loc"][-1] == "Gender"
        for error in response.json()["detail"]
    )


def test_predict_tenure_above_maximum():
    customer = CUSTOMER.copy()
    customer["Tenure"] = 99

    response = client.post("/predict", json=customer)

    assert response.status_code == 422
    assert any(
        error["loc"][-1] == "Tenure"
        for error in response.json()["detail"]
    )


def test_predict_invalid_number_of_products():
    customer = CUSTOMER.copy()
    customer["NumOfProducts"] = 10

    response = client.post("/predict", json=customer)

    assert response.status_code == 422
    assert any(
        error["loc"][-1] == "NumOfProducts"
        for error in response.json()["detail"]
    )