# Bank Customer Churn Prediction
### A Hypothetical Case Study for JPMorganChase

**Author:** Nguyen My San

Independent business analytics and machine learning project using synthetic Kaggle data. This project is not affiliated with JPMorganChase and does not use its actual customer records.

## Interactive Customer Retention Dashboard
**[🚀 Launch Live Dashboard](https://customer-retention-ml-dashboard.streamlit.app/)**

The interactive dashboard transforms machine learning
predictions into actionable customer retention insights
through five integrated modules.

| Dashboard Module | Key Features |
|---|---|
| Executive Overview | Business KPIs, churn trends, model performance, and strategic insights |
| Customer Risk Prediction | Individual churn risk scoring and personalized retention recommendations |
| Batch Customer Prediction | CSV upload, batch predictions, risk segmentation, and downloadable results |
| Retention Campaign Simulator | Interactive budget planning, estimated ROI, and break-even analysis |
| Model Monitoring | Population Stability Index (PSI), feature stability, and interactive drift simulation |

**Technology Stack:** Python, Streamlit, Plotly, Pandas,
NumPy, Scikit-learn, FastAPI, Docker, and Joblib.

### How to Use the Dashboard

1. **Executive Overview**
   - Explore business KPIs, customer churn trends, and model performance.
   - Review key findings and customer retention insights.

2. **Customer Risk Prediction**
   - Enter customer information, including age, credit score, account balance, and banking activity.
   - Generate a churn risk score and review the recommended retention action.

3. **Batch Customer Prediction**
   - Download the sample CSV template.
   - Upload customer records to generate batch predictions.
   - Filter customers by risk level and download prediction results.

4. **Retention Campaign Simulator**
   - Adjust the campaign budget, contact cost, retention success rate, and value per retained customer.
   - Compare estimated net value, ROI, and break-even retention rates.

5. **Model Monitoring**
   - Review feature stability and Population Stability Index (PSI) scores.
   - Simulate data drift and observe monitoring alerts.

**Note:** The dashboard is accessible online without local installation. Use synthetic or authorized demonstration data only. Financial outcomes are illustrative estimates, not actual business results.


## 1. Executive Summary

This project delivers a reproducible customer churn decision-support prototype that ranks at-risk records, prioritizes retention outreach and estimates campaign economics. Logistic Regression and Random Forest are compared using group-disjoint training, validation and test partitions. Random Forest is selected with a decision threshold of 0.30 based on validation-set business value.

| Final outcome | Result |
|---|---:|
| Labeled observations | 165,034 |
| Recorded churn rate | 21.16% |
| Held-out test observations | 33,363 |
| Test ROC-AUC | 0.8882 |
| Test average precision | 0.7275 |
| Precision / recall | 61.36% / 71.91% |
| F1 score | 0.6622 |
| Records flagged for review | 8,370 |
| Estimated base-case net value | $121,740 |
| Automated tests | 10/10 passed |
| Delivery | FastAPI, Docker, batch PSI monitoring |

**Recommendation:** approve a controlled retention pilot only after validating representative data, eligibility, scoring timing and operational capacity. Financial results are hypothetical, not realized bank profits.

## 2. Final Project Deliverables

| Deliverable | Document |
|---|---|
| P1 – Project Proposal | [PDF](docs/Bank_Customer_Churn_JPMorganChase_P1.pdf) |
| P2 – Progress Report | [PDF](docs/Bank_Customer_Churn_JPMorganChase_P2.pdf) |
| P3 – Final Report | [PDF](docs/Bank_Customer_Churn_JPMorganChase_P3.pdf) |
| P3 – HTML Report | [HTML source / download](docs/Bank_Customer_Churn_JPMorganChase_P3.html) |
| Final Stakeholder Presentation | [PowerPoint](docs/Bank_Customer_Churn_JPMorganChase_Final_Presentation.pptx) |
| Business Objectives | [Documentation](docs/business_objectives.md) |

Download the HTML file and open it in a browser to view the rendered report. P3 supersedes earlier reported metrics.

## 3. Business Problem and Objectives

Retention managers, CRM teams, marketing teams and business analysts need to prioritize limited outreach capacity. The model supports a review queue rather than automatic customer contact. Analytical KPIs include precision, recall, F1, ROC-AUC and average precision. Pilot KPIs include incremental retention, contact cost, net contribution, complaints and opt-outs.

## 4. Dataset and Preparation

Source: [Kaggle Playground Series S4E1 – Binary Classification with a Bank Churn Dataset](https://www.kaggle.com/competitions/playground-series-s4e1/data).

- Labeled `train.csv`: 165,034 rows, 14 columns, 23,221 distinct CustomerId values, no missing cells.
- Target `Exited`: 130,113 non-exits and 34,921 exits.
- The separate competition `test.csv` is unlabeled and is not the held-out evaluation set.
- Repeated customer identifiers and conflicting labels require group-aware splitting. Counts represent observations, not necessarily unique people.
- Exclude `id`, `CustomerId` and `Surname` from model features; use CustomerId only for grouping.

| Feature type | Variables |
|---|---|
| Numeric / binary | CreditScore, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary |
| Categorical | Geography, Gender |
| Target | Exited |

Two GroupShuffleSplit stages (seed 42) produce disjoint customer groups. Numeric median imputation and scaling, and categorical most-frequent imputation and one-hot encoding are fitted on training data only.

| Partition | Rows | Purpose |
|---|---:|---|
| Train | 99,011 | Fit preprocessing and models |
| Validation | 32,660 | Compare models and select threshold |
| Held-out test | 33,363 | Final evaluation |

## 5. Exploratory Data Analysis

Inactive observations have approximately 2.4 times the churn rate of active observations (29.7% versus 12.5%). Observed churn is highest in the 51–60 age group (60.9%). Records with three or four products have high observed churn but much smaller sample sizes. These associations do not establish causal effects or justify targeting by demographic characteristics alone.

![Churn distribution](reports/01_churn_distribution.png)

![Churn by activity](reports/02_churn_by_activity.png)

Additional charts: [Products](reports/03_churn_by_products.png) · [Age](reports/04_churn_by_age.png).

## 6. Completed Machine Learning Workflow

```mermaid
flowchart LR
 A[Kaggle data] --> B[Group-aware split]
 B --> C[Training pipelines]
 C --> D[Validation and threshold selection]
 D --> E[Held-out evaluation]
 E --> F[Saved model and FastAPI]
 F --> G[Docker delivery]
 G --> H[Proposed retention review]
 B --> I[Batch PSI monitoring]
 I --> J[Proposed investigation and review]
```

Logistic Regression uses balanced class weights, max_iter=1000 and seed 42. Random Forest uses 150 trees, max_depth=12, min_samples_leaf=5 and seed 42. Both use saved scikit-learn preprocessing/classifier pipelines. The outreach workflow and outcome-based model review are proposed, not live bank operations.

## 7. Model Selection and Final Evaluation

### Validation results (threshold 0.50)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | AP |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | .7581 | .4525 | .7391 | .5613 | .8209 | .5824 |
| Random Forest | .8658 | .7630 | .5206 | .6189 | .8870 | .7254 |

![Validation ROC curves](reports/model_roc_comparison.png)

![Validation precision-recall curves](reports/model_precision_recall_comparison.png)

Both charts describe validation performance, not the final test set. Random Forest at 0.30 maximized estimated base-case net value across the evaluated threshold grid on validation data ($115,950; 7,969 flagged rows). The threshold was then applied to the held-out set.

### Final held-out results

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | .50 | .7532 | .4531 | .7382 | .5615 | .8197 | .5836 |
| Random Forest | .50 | .8631 | .7591 | .5284 | .6231 | .8882 | .7275 |
| **Random Forest** | **.30** | **.8429** | **.6136** | **.7191** | **.6622** | **.8882** | **.7275** |

A majority-class baseline has approximately 78.6% test accuracy but zero churn recall. Accuracy alone is therefore insufficient.

### Confusion matrix — Random Forest at 0.30

| Actual / Predicted | Stay | Churn |
|---|---:|---:|
| Stay | 22,987 | 3,234 |
| Churn | 2,006 | 5,136 |

The selected policy flags 25.1% of test records and captures 71.91% of recorded exits. Compared with 0.50, it flags 1,362 additional exits at the cost of 3,398 additional review records. See [final test metrics](reports/final_test_metrics.csv).

## 8. Business Impact and Sensitivity Analysis

Assumptions: one hypothetical contact per flagged record, a save rate applied to true positives and a contribution value per incremental save. Actual eligibility, deduplication and treatment effects must be measured in a pilot.

`Estimated net value = TP × save rate × value per save − flagged records × cost per contact`

| Scenario | Cost/contact | Save rate | Value/save | Test net value |
|---|---:|---:|---:|---:|
| Conservative | $15 | 10% | $150 | −$48,510 |
| Base | $10 | 20% | $200 | $121,740 |
| Optimistic | $5 | 30% | $300 | $420,390 |

Base case: 8,370 contacts, 5,136 true positives, 1,027.2 expected saves, $83,700 cost and $205,440 expected benefit. Break-even save rate is approximately 8.15%. Base-case net value exceeds the 0.50 Random Forest policy by $20,500. The conservative loss illustrates the need for controlled experimentation. Validation sensitivity results are available in [business sensitivity analysis](reports/business_sensitivity_analysis.csv).

## 9. Customer Retention Strategy

| Model score | Proposed action |
|---|---|
| High (≥0.70) | Prioritize personalized calls, resolve service issues and review suitable offers. |
| Medium (≥0.30 and <0.70) | Targeted engagement, relevant product education and account reviews. |
| Low (<0.30) | Continue standard engagement, maintain service quality and monitor satisfaction. |

Confirm eligibility, contact preferences and duplicate IDs before outreach. Set a staffing-based contact cap. Randomize eligible customers into outreach and control groups, then compare incremental retention, actual net value, subgroup outcomes, complaints and opt-outs before expanding. Model scores are not estimates of treatment response or guaranteed calibrated probabilities.

## Interactive Banking Decision Support Dashboard

The project includes an interactive Streamlit application
that integrates machine learning, business analytics,
financial simulation, and model monitoring into a unified
customer retention decision support platform.

### Dashboard Features

| Module | Description |
|---|---|
| Executive Overview | Business KPIs, customer churn analysis, model performance, and financial insights. |
| Customer Risk Prediction | Individual customer risk assessment and personalized retention recommendations. |
| Batch Customer Prediction | CSV upload, batch risk scoring, customer prioritization, and downloadable prediction results. |
| Retention Campaign Simulator | Interactive budget planning, financial sensitivity analysis, estimated ROI, and break-even analysis. |
| Model Monitoring | Population Stability Index (PSI), feature stability analysis, and interactive data drift simulation. |

### Run the Dashboard Locally

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Launch the Streamlit application from the repository root:

```bash
python -m streamlit run app/Executive_Overview.py
```

Open the application in your browser:

http://localhost:8501

### Dashboard Technology Stack

- Streamlit
- Plotly
- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib

### Responsible Use

The application uses synthetic customer data and is
intended for educational and analytical demonstration.

Individual and batch predictions use equal-weight
geographic score averaging when geography is not provided.
This scoring approach has not been independently validated.

Financial projections represent hypothetical scenarios,
not actual business outcomes.

This independent academic project is not affiliated
with JPMorgan Chase.

## 10. Repository Structure

The repository follows a modular architecture integrating
data analysis, machine learning, interactive dashboards,
API deployment, automated testing, and MLOps monitoring.

```text
jpmorganchase-customer-churn-prediction/
│
├── .devcontainer/                # Development environment configuration
│   └── devcontainer.json
│
├── .streamlit/                   # Streamlit theme and configuration
│   └── config.toml
│
├── api/                          # REST API for model inference
│   └── main.py
│
├── app/                          # Interactive decision-support dashboard
│   ├── Executive_Overview.py     # Executive KPIs and business insights
│   └── pages/
│       ├── 1_Customer_Risk_Prediction.py
│       ├── 2_Batch_Customer_Prediction.py
│       ├── 3_Retention_Campaign_Simulator.py
│       └── 4_Model_Monitoring.py
│
├── artifacts/                    # Trained models and monitoring baseline
│   ├── logistic_regression_pipeline.joblib
│   ├── random_forest_pipeline.joblib
│   └── monitoring_baseline.json
│
├── data/                         # Synthetic customer datasets
│   ├── train.csv
│   └── test.csv
│
├── docs/                         # Reports, presentations and documentation
│
├── reports/                      # Model evaluation and business analysis
│   ├── data_quality.csv
│   ├── model_comparison.csv
│   ├── logistic_regression_metrics.csv
│   ├── random_forest_metrics.csv
│   ├── final_test_metrics.csv
│   ├── threshold_business_analysis.csv
│   ├── business_sensitivity_analysis.csv
│   ├── monitoring_report.json
│   └── ...                       # EDA charts and evaluation visualizations
│
├── src/                          # Data processing and machine learning
│   ├── preprocess.py
│   ├── train_model.py
│   ├── train_random_forest.py
│   ├── evaluate_final.py
│   ├── monitor_model.py
│   └── ...                       # Supporting analytics scripts
│
├── tests/                        # Automated testing and validation
│   ├── test_api.py
│   └── test_monitor_model.py
│
├── .dockerignore                 # Docker build exclusions
├── .gitignore                    # Git tracking exclusions
├── Dockerfile                    # Containerized API deployment
├── requirements.txt              # Project dependencies
├── requirements-lock.txt         # Verified local dependency versions
└── README.md                     # Project overview and documentation
```

### Interactive Dashboard Components

Selected project files are shown; additional analysis scripts and reports may also be present.


## 11. How to Run on macOS and Windows

Run commands from the repository root. Python 3.14.10 was used in the verified macOS environment; Docker uses Python 3.12-slim. The lock file records the macOS environment, not a universal cross-platform lock.

### Step 1 — Clone the repository (both platforms)

Prerequisites: Git, Python and pip. Docker Desktop is optional.

```bash
git clone https://github.com/nguyenmysan/jpmorganchase-customer-churn-prediction.git
cd jpmorganchase-customer-churn-prediction
```

### Step 2A — macOS (Terminal)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Step 2B — Windows (PowerShell)

Use this instead of Step 2A.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If activation is blocked, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` and retry activation.

Windows commands are provided for convenience and have not been independently verified. If `data/train.csv` is absent after cloning, obtain the labeled file from Kaggle under its applicable terms and place it at that path. Do not substitute the unlabeled competition test file.

### Step 3 — Verify existing artifacts without retraining (both platforms)

```bash
python -c "from joblib import load; from sklearn.utils.validation import check_is_fitted; models=[load('artifacts/logistic_regression_pipeline.joblib'),load('artifacts/random_forest_pipeline.joblib')]; [check_is_fitted(m) for m in models]; print('Both fitted pipelines: PASS')"
python -m pytest -v tests/
python -m src.evaluate_final
python -m src.monitor_model
```

Expected: both models load as fitted pipelines; 10 tests pass; final test metrics and monitoring reports are generated. Only load trusted joblib artifacts. If model loading fails due to dependency differences, use the recorded compatible environment or retrain in a separate working copy.

### Step 4 — Optional model retraining (both platforms)

```bash
python src/preprocess.py
python src/train_model.py
python src/train_random_forest.py
python -m src.evaluate_final
python -m src.monitor_model
python -m pytest -v tests/
```

Rebuilding may overwrite artifacts and reports; preserve the submitted versions first. Compare outputs against the published P3 metrics. Exact cross-platform numerical reproduction is not guaranteed.

## 12. FastAPI Prediction Service (macOS and Windows)

```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Open [Swagger UI](http://127.0.0.1:8000/docs). Available endpoints: `GET /`, `GET /health`, `POST /predict`.

Verified synthetic request for `/predict`:

```json
{
  "CreditScore": 650,
  "Geography": "Germany",
  "Gender": "Female",
  "Age": 45,
  "Tenure": 5,
  "Balance": 120000,
  "NumOfProducts": 1,
  "HasCrCard": 1,
  "IsActiveMember": 0,
  "EstimatedSalary": 75000
}
```

Verified HTTP 200 response:

```json
{
  "churn_probability": 0.8388,
  "predicted_churn": 1,
  "risk_level": "High",
  "threshold": 0.3,
  "recommended_action": "Prioritize for personalized retention outreach"
}
```

Changing Age to -45 produces HTTP 422 input validation failure. The response is a synthetic demonstration, not a real customer assessment.

## 13. Docker Deployment (macOS and Windows)

Start Docker Desktop and stop the local Uvicorn service before binding the same port.

### Build (both platforms)

```bash
docker build -t bank-churn-api:final .
```

### Run on macOS

```bash
docker run --rm -d --name bank-churn-final -p 8000:8000 -v "$PWD/artifacts:/app/artifacts:ro" bank-churn-api:final
curl http://127.0.0.1:8000/health
```

### Run on Windows PowerShell

```powershell
docker run --rm -d --name bank-churn-final -p 8000:8000 --mount "type=bind,source=$((Get-Location).Path)\artifacts,target=/app/artifacts,readonly" bank-churn-api:final
```

Verify with `docker ps` and open http://localhost:8000/health in your browser.

Open http://localhost:8000/docs and submit the same JSON request. Verified local container results: healthy service, model loaded, identical prediction 0.8388 (High). Artifacts are mounted read-only, not baked into the image.

```bash
docker stop bank-churn-final
```

## 14. MLOps: Batch Feature Drift Monitoring

```bash
python -m src.monitor_model
```

The Population Stability Index (PSI) compares the training reference (99,011 rows) with validation (32,660 rows). All ten features were below the configured 0.20 threshold. A simulated age shift of +25 years triggered an Age alert (PSI 10.343909).

Reproduce the simulated drift without overwriting the normal monitoring report:

```python
import json
from src.preprocess import load_data, split_data
from src.monitor_model import monitor

with open("artifacts/monitoring_baseline.json") as f:
    baseline = json.load(f)
_, validation, _ = split_data(load_data())
shifted = validation.copy()
shifted["Age"] += 25
report = monitor(baseline, shifted)
assert report["feature_results"]["Age"]["drift_detected"]
print(report["feature_results"]["Age"])
```

Run this snippet in Python from the repository root after generating the baseline. Investigate data quality, population changes and labeled performance before deciding whether to retrain. PSI is not proof of performance degradation. No continuous production monitoring or automatic retraining is claimed.

Evidence: [monitoring report](reports/monitoring_report.json) · [reference baseline](artifacts/monitoring_baseline.json).

## 15. Quality Assurance and Reproducibility

| Check | Owner-reported result |
|---|---|
| Saved Logistic Regression and Random Forest reload | PASS; fitted without retraining |
| Automated testing | 10 passed, 1 dependency deprecation warning |
| Final held-out evaluation | PASS |
| FastAPI valid and invalid requests | HTTP 200 / 422 |
| Docker build, health and prediction | PASS |
| Normal and simulated drift checks | PASS |
| Independent peer reproduction | Pending |

Verified macOS versions include Python 3.14.10, pandas 2.3.3, numpy 2.5.5, scikit-learn 1.9.1, joblib 1.6.0, FastAPI 0.163.1, uvicorn 0.54.0 and pytest 9.2.0. See [dependency snapshot](requirements-lock.txt).

### Expected outputs and evidence

| Output | Purpose |
|---|---|
| [Logistic Regression pipeline](artifacts/logistic_regression_pipeline.joblib) | Saved fitted model |
| [Random Forest pipeline](artifacts/random_forest_pipeline.joblib) | Selected fitted model |
| [Data quality](reports/data_quality.csv) | Dataset audit |
| [Model comparison](reports/model_comparison.csv) | Validation metrics |
| [Threshold analysis](reports/threshold_business_analysis.csv) | Validation policy selection |
| [Final test metrics](reports/final_test_metrics.csv) | Held-out evaluation |
| [Monitoring report](reports/monitoring_report.json) | Batch drift evidence |

## 16. Final Delivery and Improvements

The final release includes both fitted artifacts, explicit held-out evaluation, verified API responses, successful local Docker execution, simulated drift testing, dependency documentation and updated PDF, HTML and stakeholder presentation. Earlier artifacts were omitted by an ignore rule; the corrected package includes the saved models. Independent peer validation is still pending. Academic feedback records are maintained separately.

## 17. Limitations and Next Steps

- Synthetic observations do not establish real-world bank performance, causal churn drivers or intervention effectiveness.
- Repeated identifiers and inconsistent labels limit customer-level interpretation; a production dataset needs a defined observation date and churn horizon.
- Validate score calibration, subgroup errors, data availability, privacy, consent and eligibility before any real deployment.
- Financial assumptions require a randomized pilot and actual cost and outcome measurement.
- The local API and container are prototypes, not production-secured services. Authentication, access controls, operational monitoring and governance would be required.
- Independent reproduction and cross-platform verification remain outstanding.

## 18. References

- [Kaggle competition data](https://www.kaggle.com/competitions/playground-series-s4e1/data)
- Cox, D. R. (1958). The regression analysis of binary sequences. [DOI](https://doi.org/10.1111/j.2517-6161.1958.tb00292.x)
- Breiman, L. (2001). Random forests. [DOI](https://doi.org/10.1023/A:1010933404324)
- [scikit-learn: GroupShuffleSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupShuffleSplit.html)
- [scikit-learn: Common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html)
- [scikit-learn: Model persistence](https://scikit-learn.org/stable/model_persistence.html)
- [FastAPI: Request body](https://fastapi.tiangolo.com/tutorial/body/)
- [Docker: Bind mounts](https://docs.docker.com/engine/storage/bind-mounts/)


