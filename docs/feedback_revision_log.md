
# Feedback and Revision Log

**Project:** Bank Customer Churn Prediction  
**Case Study:** JPMorgan Chase (Hypothetical)  
**Author:** Nguyen My San  


## 1. Purpose

This document summarizes feedback, corrective actions, technical improvements, and supporting evidence from P1 and P2 through the final project delivery.

## 2. Feedback and Revision Summary

| Stage | Feedback / Issue | Revision Made | Supporting Evidence |
|---|---|---|---|
| P1 | No point recovery requested | Extended the initial project proposal and exploratory analysis into a complete machine learning pipeline. | Final Report |
| P2 | Missing fitted model artifacts in the GitHub repository | Uploaded both previously trained Logistic Regression and Random Forest pipelines. | [Model Artifacts](../artifacts/) |
| P2 | Model files were unintentionally excluded by the `.gitignore` configuration | Corrected artifact tracking and uploaded both fitted models. | [Git Ignore](../.gitignore) |
| P2 | Model reproducibility verification | Successfully reloaded both saved pipelines and verified their fitted status using `check_is_fitted`. | [Model Artifacts](../artifacts/) |

## 3. Final Delivery Improvements

The following improvements were independently implemented to strengthen the final product.

| Area | Improvement | Supporting Evidence |
|---|---|---|
| Final Evaluation | Completed held-out test evaluation using 33,363 observations. | [Final Test Metrics](../reports/final_test_metrics.csv) |
| Model Selection | Selected Random Forest with a validation-based decision threshold of 0.30. | [Threshold Analysis](../reports/threshold_business_analysis.csv) |
| Business Value | Evaluated conservative, base, and optimistic financial scenarios and calculated the break-even retention rate. | Final Report |
| Business Recommendations | Developed risk-based customer retention strategies and a controlled pilot recommendation. | Final Report and Presentation |
| FastAPI | Implemented prediction and health endpoints and verified successful predictions and input validation. | [API Source](../api/main.py) |
| Docker | Successfully built and executed the containerized prediction service. | [Dockerfile](../Dockerfile) |
| MLOps | Implemented PSI-based feature drift monitoring and verified detection using a simulated age distribution shift. | [Monitoring Source](../src/monitor_model.py) |
| Automated Testing | Successfully passed all 10 automated tests. | [Test Suite](../tests/) |
| Reproducibility | Documented installation, execution instructions, dependencies, and expected outputs. | [README](../README.md) |
| Dependency Management | Recorded the verified local Python dependency versions. | [Dependency Lock File](../requirements-lock.txt) |
| Stakeholder Communication | Updated the final PDF report, rendered HTML report, and stakeholder presentation. | [Project Documents](./) |

## 4. Final Verification Results

| Verification Item | Result |
|---|---|
| Logistic Regression artifact reload | PASS |
| Random Forest artifact reload | PASS |
| Fitted model validation | PASS |
| Customer-level data leakage check | PASS |
| Held-out test evaluation | PASS |
| FastAPI prediction request | HTTP 200 |
| Invalid API input validation | HTTP 422 |
| Docker build and execution | PASS |
| Baseline drift monitoring | No drift detected across 10 features |
| Simulated drift detection | PASS – Age PSI: 10.3439 |
| Automated testing | 10/10 tests passed |
| Independent peer validation | Pending |

## 5. P2 Point Reconsideration Request

The fitted Logistic Regression and Random Forest model artifacts were trained and saved before the P2 submission deadline. However, my `.gitignore` configuration unintentionally excluded `.joblib` files from the GitHub repository.

Both trained model artifacts have now been uploaded, successfully reloaded, and verified to be fitted.

Supporting evidence:

- [Logistic Regression Pipeline](../artifacts/logistic_regression_pipeline.joblib)
- [Random Forest Pipeline](../artifacts/random_forest_pipeline.joblib)
- [Model Artifacts Directory](../artifacts/)
- [Final Evaluation Source](../src/evaluate_final.py)
- [Final Test Metrics](../reports/final_test_metrics.csv)

I respectfully request reconsideration of the points deducted for the missing fitted model artifacts in P2, based on the completed corrective actions and supporting evidence.

## 6. Conclusion

The final project incorporates corrective actions and additional improvements in predictive modeling, business decision-making, reproducibility, API deployment, containerization, and model monitoring.

All financial projections are hypothetical estimates based on synthetic data and do not represent actual JPMorgan Chase business outcomes.

This project is an independent academic case study and is not affiliated with JPMorgan Chase.
