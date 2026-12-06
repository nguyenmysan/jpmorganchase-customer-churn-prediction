
# Feedback and Revision Log

**Project:** Bank Customer Churn Prediction  
**Case Study:** JPMorgan Chase (Hypothetical)  
**Author:** Nguyen My San  


## 1. Purpose

This document summarizes project feedback, corrective actions, technical improvements, and supporting evidence across P1, P2, and the final project delivery.

## 2. Feedback and Revision Summary

| Stage | Feedback / Issue | Revision Made | Supporting Evidence |
|---|---|---|---|
| P1 | Initial project development | Extended the initial proposal and exploratory analysis into a complete machine learning pipeline. | [P1 Report](./Bank_Customer_Churn_JPMorganChase_P1.pdf) |
| P2 | Missing fitted model artifacts in the GitHub repository | Uploaded both previously trained Logistic Regression and Random Forest pipelines. | [Model Artifacts](../artifacts/) |
| P2 | Model artifacts unintentionally excluded by the `.gitignore` configuration | Corrected artifact tracking and included both fitted model files in the repository. | [Git Ignore](../.gitignore) |
| P2 | Model reproducibility verification | Successfully reloaded both saved pipelines and confirmed their fitted status using `check_is_fitted`. | [Model Artifacts](../artifacts/) |

## 3. Final Delivery Improvements

The following improvements were implemented to strengthen the analytical quality, business value, technical reliability, and reproducibility of the final product.

| Area | Improvement | Supporting Evidence |
|---|---|---|
| Final Evaluation | Completed held-out test evaluation using 33,363 observations. | [Final Test Metrics](../reports/final_test_metrics.csv) |
| Model Selection | Selected Random Forest with a validation-based decision threshold of 0.30. | [Threshold Analysis](../reports/threshold_business_analysis.csv) |
| Data Integrity | Verified customer-level separation across training, validation, and test datasets to prevent customer overlap. | [Preprocessing Source](../src/preprocess.py) |
| Business Value | Evaluated conservative, base, and optimistic financial scenarios and calculated the break-even retention rate. | [Final Report](./Bank_Customer_Churn_JPMorganChase_P3.pdf) |
| Business Recommendations | Developed risk-based customer retention strategies and a controlled pilot recommendation. | [Final Report](./Bank_Customer_Churn_JPMorganChase_P3.pdf) and [Presentation](./Bank_Customer_Churn_JPMorganChase_Final_Presentation.pptx) |
| FastAPI | Implemented prediction and health endpoints and verified successful predictions and input validation. | [API Source](../api/main.py) |
| Docker | Successfully built and executed the containerized prediction service. | [Dockerfile](../Dockerfile) |
| MLOps | Implemented PSI-based feature drift monitoring and verified detection using a simulated age distribution shift. | [Monitoring Source](../src/monitor_model.py) and [Monitoring Report](../reports/monitoring_report.json) |
| Automated Testing | Successfully passed all 10 automated tests. | [Test Suite](../tests/) |
| Reproducibility | Documented installation procedures, execution instructions, dependencies, and expected outputs. | [README](../README.md) |
| Dependency Management | Recorded the verified local Python dependency versions. | [Dependency Lock File](../requirements-lock.txt) |
| Stakeholder Communication | Updated the final PDF report, rendered HTML report, and stakeholder presentation. | [PDF Report](./Bank_Customer_Churn_JPMorganChase_P3.pdf), [HTML Report](./Bank_Customer_Churn_JPMorganChase_P3.html), and [Presentation](./Bank_Customer_Churn_JPMorganChase_Final_Presentation.pptx) |

## 4. Final Verification Results

| Verification Item | Result |
|---|---|
| Logistic Regression artifact reload | PASS |
| Random Forest artifact reload | PASS |
| Fitted model validation | PASS |
| Customer-level data leakage check | PASS |
| Held-out test evaluation | PASS |
| FastAPI prediction request | HTTP 200 – Successful |
| Invalid API input validation | HTTP 422 – Correctly rejected |
| Docker build and execution | PASS |
| Baseline drift monitoring | No drift detected across 10 features |
| Simulated drift detection | PASS – Age PSI: 10.3439 |
| Automated testing | 10/10 tests passed |

## 5. P2 Corrective Actions and Point Reconsideration

The Logistic Regression and Random Forest models were trained and saved before the P2 submission deadline. However, the `.gitignore` configuration unintentionally excluded `.joblib` files from the GitHub repository, resulting in the omission of the fitted model artifacts.

The issue has since been addressed through the following corrective actions:

- Corrected the repository artifact tracking configuration.
- Uploaded both fitted machine learning pipelines.
- Successfully reloaded both saved model artifacts.
- Verified fitted model status using `check_is_fitted`.
- Confirmed successful predictions using the saved pipelines.
- Completed held-out test evaluation without retraining the models.

### Supporting Evidence

- [Logistic Regression Pipeline](../artifacts/logistic_regression_pipeline.joblib)
- [Random Forest Pipeline](../artifacts/random_forest_pipeline.joblib)
- [Model Artifacts Directory](../artifacts/)
- [Git Ignore Configuration](../.gitignore)
- [Final Evaluation Source](../src/evaluate_final.py)
- [Final Test Metrics](../reports/final_test_metrics.csv)

Based on the completed corrective actions and supporting evidence, reconsideration of the points deducted for the missing fitted model artifacts in P2 is respectfully requested, subject to instructor review.

## 6. Conclusion

The final project incorporates corrective actions and additional improvements in predictive modeling, business decision-making, reproducibility, API deployment, containerization, automated testing, and model monitoring.

These improvements strengthen the project's analytical reliability, technical reproducibility, and practical value as a customer retention decision-support solution.

All financial projections are hypothetical estimates based on synthetic data and do not represent actual JPMorgan Chase business outcomes.

This project is an independent academic case study and is not affiliated with JPMorgan Chase.
