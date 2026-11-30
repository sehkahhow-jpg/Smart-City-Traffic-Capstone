# Part 3 – Machine Learning, Deep Learning, MLOps and Responsible AI

This part turns the Part 2 feature dataset into an AI solution for the I-94 corridor: models that
predict traffic volume and a proxy accident-risk level, a travel-time recommendation engine, MLflow
experiment tracking and model versioning, a FastAPI deployment mock-up, drift monitoring with
PASS / ALERT status, and a responsible AI evaluation.

> **Accident data: a documented proxy was used, not a real accident dataset.**
> No accident records were sourced. The classification target `high_risk` is a proxy label, defined
> exactly as in the brief: an hour is high risk when congestion is **High or Severe** **and** the
> weather is **Thunderstorm, Squall or Snow**, or visibility is low (**Fog, Mist, Haze or Smoke**).
> 3,769 of 40,575 hours (9.3%) are high risk. The label is created in `common.py`
> (`add_proxy_label`), every API response repeats that it is a proxy, and its risks are discussed in
> `responsible_ai_report.pdf` (Section 3).

**Folder name:** the brief asks for a folder named `capstone_part3`. In this repository the same
content is in `part3_machine_learning/`, following the suggested repository structure.

## Folder structure

```
part3_machine_learning/
├── common.py                          Shared settings: paths, feature list, proxy label, time split, logging set-up
├── notebooks/
│   ├── 01_supervised_models.ipynb             Task 1: risk classifier and traffic volume regressor
│   ├── 02_unsupervised_clustering_rules.ipynb Task 2: K-means clustering and association rules (Apriori)
│   ├── 03_lstm_and_shap.ipynb                 Task 3: LSTM traffic model and SHAP explainability
│   ├── 04_mlflow_tracking_and_versioning.ipynb Task 4 + 6.1/6.2: MLflow tracking, registry, versions
│   ├── 05_recommendation_system.ipynb         Task 5: travel-time recommendations
│   ├── 06_deployment_and_monitoring.ipynb     Task 6.3-6.5: API results, drift monitoring, alerting
│   └── 07_bias_fairness.ipynb                 Task 7: evidence for the responsible AI report
├── models/                            Saved models (joblib, Keras) and result tables (CSV)
├── mlflow/
│   ├── mlflow.db                      MLflow tracking store and Model Registry (SQLite)
│   └── artifacts/                     Logged model files and charts
├── recommendation_system/
│   └── recommendation_engine.py       TravelRecommender class (uses the MLflow production model)
├── deployment/
│   ├── app.py                         FastAPI service: /health, /predict, /recommend
│   ├── test_api.py                    Sends 7 example requests (2 invalid) to the running API
│   └── sample_responses.json          Saved answers from the last test run
├── monitoring/
│   ├── monitor.py                     Feature drift (PSI) and prediction error drift (monthly MAE)
│   ├── monitoring_results.csv         PASS / ALERT result of every check
│   ├── monitoring_dashboard.png       Dashboard image
│   └── monitoring_report.html         HTML report of the same results
├── reports/                           Task 7 evidence tables (CSV)
├── figures/                           Charts from every notebook (t1_... to t7_...)
├── logs/                              Log file from each notebook and script
├── responsible_ai_report.pdf / .docx  Bias and fairness report with governance and sustainability (Task 7)
├── final_capstone_report.pdf / .docx  Methodology and findings across every task
├── requirements.txt
└── README.md
```

## Data and train / test split

All models use `../part2_python/output/traffic_features.csv` (40,575 hours x 42 columns), created by
the Part 2 pipeline. The data is split by time, so that models always learn from the past and are
tested on the future:

| Set | Period | Hours | Used for |
|---|---|---|---|
| Train | Oct 2012 – Dec 2016 | 25,329 | Training every model |
| Test | Jan – Dec 2017 | 8,713 | Comparing models |
| Live | Jan – Sep 2018 | 6,533 | "New data after deployment" for monitoring (Task 6) |

`traffic_volume` and `congestion_category` are never used as input features, because the targets are
built from them.

## Requirements

Python 3.10 or later. Install the libraries with:

```
pip install -r requirements.txt
```

## How to run

Run the Part 2 pipeline first (`python run_pipeline.py` in `part2_python`) so that the feature
dataset exists. Then open Jupyter from the repository folder and run the notebooks **in order**,
each with **Kernel → Restart & Run All**:

| Order | Notebook | Needs |
|---|---|---|
| 1 | `01_supervised_models` | Part 2 output |
| 2 | `02_unsupervised_clustering_rules` | Part 2 output |
| 3 | `03_lstm_and_shap` | model from notebook 01 |
| 4 | `04_mlflow_tracking_and_versioning` | results from notebooks 01 and 03 |
| 5 | `05_recommendation_system` | MLflow production model from notebook 04 |
| 6 | `06_deployment_and_monitoring` | `deployment/sample_responses.json` (see API steps below) |
| 7 | `07_bias_fairness` | notebooks 01, 03 and 04 |

Notebook 04 rebuilds the MLflow store each time it runs. Stop the MLflow dashboard before running
it, because Windows cannot delete `mlflow.db` while it is open.

### MLflow dashboard

```
cd part3_machine_learning/mlflow
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open http://127.0.0.1:5000. **Experiments** shows both experiments and all runs; **Model registry**
shows `traffic-volume-model` (versions 1–4) and `risk-classifier-model` (versions 1–2). Press
Ctrl + C to stop.

### API (Task 6.3)

Terminal 1, keep it open:
```
cd part3_machine_learning/deployment
python -m uvicorn app:app --port 8000
```
Open http://127.0.0.1:8000/docs to try the endpoints in the browser.

Terminal 2:
```
cd part3_machine_learning/deployment
python test_api.py
```
This sends 7 requests, including an invalid date (HTTP 400) and an unknown weather type (HTTP 422),
and saves the answers to `sample_responses.json`. Stop the API with Ctrl + C.

Example request to `POST /predict`:
```json
{"date_time": "2026-12-01 08:00", "weather": "Rain", "temp_c": 2, "is_holiday": false}
```
Answer (shortened): `5,576 vehicles per hour, congestion Severe, proxy risk probability 0.062`.

### Monitoring and alerting (Task 6.4–6.5)

```
cd part3_machine_learning/monitoring
python monitor.py
```
This compares the 2018 live data with the training data and writes `monitoring_results.csv`,
`monitoring_dashboard.png` and `monitoring_report.html`. Each ALERT is also logged as a WARNING.

## Main results

| Task | Result |
|---|---|
| 1 Classification (proxy risk) | Random Forest F1 0.958, ROC AUC 0.999; Logistic Regression F1 0.836 (scores are high because the label is a rule built from the inputs) |
| 1 Regression (traffic volume) | Gradient Boosting MAE 235, R² 0.965; Random Forest MAE 242; Linear Regression MAE 802 |
| 2 Unsupervised | K-means: 6 traffic-condition clusters; Apriori: 89 rules that predict congestion |
| 3 Deep learning | LSTM (24-hour sequences) MAE 197, R² 0.979; SHAP on Gradient Boosting: time of day is the strongest driver |
| 4 MLflow | 2 experiments, 8 runs, 2 registered models; version 3 (tuned Gradient Boosting, MAE 234.9) is `production`, linear model is `baseline` |
| 5 Recommendations | Weekday, clear weather: travel at 10:00 instead of 07:00 for about 27% less traffic |
| 6 Monitoring | 2018 status ALERT (3 of 13 checks): cloud-cover recording change and higher errors in January and April (snowstorms) |
| 7 Responsible AI | Error on holidays is 17% of traffic vs 5.6% on weekdays; the proxy label cannot flag risk in clear weather |

## Logging

Every notebook and script uses Python's `logging` module (`logging.getLogger(__name__)` in each
module, handlers set up once in `common.setup_logging`). INFO messages mark milestones such as data
loaded or model saved; WARNING messages mark noteworthy events such as skipped rows, small samples or
monitoring alerts. `print()` is used only for output meant to be read directly: the API answers in
`test_api.py`, and results shown in notebook cells (for example the recommendation text). It is not
used for status or progress messages.
