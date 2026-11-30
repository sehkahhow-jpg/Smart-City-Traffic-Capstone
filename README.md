# Smart City Traffic Intelligence – Capstone

NUS SOC AMLDS capstone project: from data analytics to AI-powered mobility, using the
**Metro Interstate Traffic Volume** dataset (hourly westbound traffic on Interstate 94 between
Minneapolis and St Paul, October 2012 to September 2018, with weather and holiday information).

The project has three connected parts. Each part uses the output of the previous one, so the same
cleaned data (one row per hour, 40,575 hours) is used from the SQL analysis through to the deployed
model.

| Part | Folder | What it contains | Report |
|---|---|---|---|
| 1. Data analytics | [`part1_data_analytics/`](part1_data_analytics/) | SQL analysis, statistics and correlation, probability, Power BI dashboard | [`Part1_Insights_Report.pdf`](part1_data_analytics/Part1_Insights_Report.pdf) |
| 2. Python data engineering | [`part2_python/`](part2_python/) | Cleaning pipeline, feature engineering, charts, command-line app | [`Part2_Report.pdf`](part2_python/Part2_Report.pdf) |
| 3. Machine learning and AI | [`part3_machine_learning/`](part3_machine_learning/) | Supervised and unsupervised ML, LSTM and SHAP, MLflow, recommendation engine, FastAPI deployment, monitoring, responsible AI | [`final_capstone_report.pdf`](part3_machine_learning/final_capstone_report.pdf), [`responsible_ai_report.pdf`](part3_machine_learning/responsible_ai_report.pdf) |

**Accident data:** no real accident dataset was used. Part 3 uses a documented proxy label for
accident risk (High/Severe congestion combined with severe weather or low visibility), as explained
in the [Part 3 README](part3_machine_learning/README.md).

## Repository structure

```
smart-city-traffic-capstone/
├── data/
│   └── Metro_Interstate_Traffic_Volume.csv      Raw dataset (48,204 rows)
├── part1_data_analytics/
│   ├── sql/traffic_queries.sql                  All SQL queries (Task 1)
│   ├── task1_sql_analysis.ipynb                 Runs the SQL queries on SQLite (traffic.db)
│   ├── task2_statistics_correlation.ipynb       Descriptive statistics and correlation
│   ├── task3_probability.ipynb                  Probability and conditional probability
│   ├── traffic_dashboard.pbix                   Power BI dashboard (Task 4)
│   ├── figures/                                 Charts and Power BI screenshots
│   └── Part1_Insights_Report.pdf / .docx
├── part2_python/
│   ├── pipeline.py, feature_engineering.py, visualizations.py
│   ├── run_pipeline.py                          Runs the whole pipeline and writes pipeline.log
│   ├── mini_app/                                Menu-based command-line app (traffic_cli.py) and app.log
│   ├── output/                                  traffic_clean.csv and traffic_features.csv
│   ├── figures/                                 fig1 to fig4
│   ├── README.md, requirements.txt
│   └── Part2_Report.pdf / .docx
└── part3_machine_learning/
    ├── notebooks/ (01 to 07), models/, mlflow/, deployment/,
    │   recommendation_system/, monitoring/, reports/, figures/, logs/
    ├── final_capstone_report.pdf / .docx
    ├── responsible_ai_report.pdf / .docx
    ├── README.md, requirements.txt
    └── common.py
```

### Folder names compared with the brief

The brief and the suggested repository structure use slightly different names. The content is the
same; only the names differ:

| Name in the brief / suggested structure | Folder or file in this repository |
|---|---|
| `capstone_part2` | `part2_python/` |
| `cli_app/` | `part2_python/mini_app/` |
| `sql/`, `statistics/`, `powerbi/` (Part 1) | `part1_data_analytics/sql/`; statistics and probability notebooks and the `.pbix` file are in `part1_data_analytics/` |
| `capstone_part3` | `part3_machine_learning/` |
| `responsible_ai_report.pdf` (bias and fairness report) | `part3_machine_learning/responsible_ai_report.pdf` |

## How to run

The parts must be run in order, because each part uses the previous part's output.

1. **Part 1:** open the notebooks in `part1_data_analytics/` in Jupyter and run them in order
   (task 1 to task 3). Open `traffic_dashboard.pbix` in Power BI Desktop.
2. **Part 2:** in `part2_python/`, run `pip install -r requirements.txt`, then
   `python run_pipeline.py` to create the cleaned and feature datasets in `output/`. Start the
   command-line app with `python mini_app/traffic_cli.py`. See the [Part 2 README](part2_python/README.md).
3. **Part 3:** install `part3_machine_learning/requirements.txt`, then run notebooks 01 to 07 in
   order. The API and monitoring steps are in the [Part 3 README](part3_machine_learning/README.md).

## Main findings

- Traffic on this corridor follows the commuting timetable: weekday peaks at 07:00 and 16:00–17:00,
  and much lower traffic at night and at weekends. Time of day and day type explain far more of the
  variation in traffic than weather does (Parts 1 to 3).
- The deployed Gradient Boosting model predicts hourly traffic with an error of about 7% of average
  traffic; the LSTM is more accurate when recent traffic counts are available.
- Travelling at 10:00 instead of 07:00 on a weekday means about 27% less traffic.
- Model quality is lower for holidays, nights, weekends and major snowstorms, which are rare in the
  data. These limits, and the risks of the proxy label, are discussed in the responsible AI report.
