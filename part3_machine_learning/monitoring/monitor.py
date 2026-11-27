"""
monitor.py - Task 6.4 and 6.5: model monitoring and alerting.

Simulates monitoring the deployed traffic model on new "live" data (2018),
which the model never saw during training (2012-2016) or testing (2017).

Checks (Task 6.4):
    1. Feature distribution drift - Population Stability Index (PSI) between the
       training data and the live data, for the main model inputs and the target.
       The training data is limited to the same calendar months as the live data
       (January-September), so normal seasonal differences are not reported as drift.
    2. Prediction error drift - the production model's MAE for each live month
       compared with its MAE on the 2017 test year (the baseline).

Alerting (Task 6.5):
    PSI < 0.2                       -> PASS   (distribution is stable)
    PSI >= 0.2                      -> ALERT  (distribution has shifted)
    monthly MAE <= 1.2 x baseline   -> PASS
    monthly MAE >  1.2 x baseline   -> ALERT  (error more than 20% above normal)
    Overall status is ALERT if any check is ALERT. Every ALERT is logged as a WARNING.

Outputs (in the monitoring folder): monitoring_results.csv, monitoring_dashboard.png
and monitoring_report.html.

How to run (from the part3_machine_learning folder):
    python monitoring/monitor.py
"""

import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

PART3_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PART3_DIR))
import common  # noqa: E402

logger = logging.getLogger(__name__)

MONITOR_DIR = PART3_DIR / "monitoring"
PSI_ALERT = 0.2
ERROR_RATIO_ALERT = 1.2
NUMERIC_FEATURES = ["temp_scaled", "clouds_scaled", "traffic_volume"]
DECIMAL_COLUMNS = ["hour_sin", "hour_cos", "dow_sin", "dow_cos",
                   "temp_scaled", "rain_scaled", "snow_scaled", "clouds_scaled"]


# ---------------- drift measures ----------------

def psi_numeric(reference, current, bins=10):
    """PSI for a numeric column, using decile bins from the reference data."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    ref_share = np.clip(np.histogram(reference, edges)[0] / len(reference), 1e-4, None)
    cur_share = np.clip(np.histogram(current, edges)[0] / len(current), 1e-4, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def psi_categorical(reference, current):
    """PSI for a categorical column (share of each category)."""
    categories = sorted(set(reference) | set(current))
    ref_share = reference.value_counts(normalize=True).reindex(categories, fill_value=0).clip(lower=1e-4)
    cur_share = current.value_counts(normalize=True).reindex(categories, fill_value=0).clip(lower=1e-4)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


# ---------------- model ----------------

def load_production_model():
    """Production model from the MLflow registry, or the saved Task 1 model as a fallback."""
    try:
        import mlflow
        logging.getLogger("mlflow").setLevel(logging.ERROR)
        mlflow.set_tracking_uri("sqlite:///" + (PART3_DIR / "mlflow" / "mlflow.db").as_posix())
        model = mlflow.pyfunc.load_model("models:/traffic-volume-model@production")
        logger.info("Monitoring model: models:/traffic-volume-model@production")
        return model
    except Exception as error:
        import joblib
        logger.warning("MLflow production model not available (%s); using traffic_regressor_gb_v1.joblib", error)
        return joblib.load(common.MODEL_DIR / "traffic_regressor_gb_v1.joblib")


def predict(model, df):
    X = df[common.FEATURES].copy()
    integer_columns = [c for c in common.FEATURES if c not in DECIMAL_COLUMNS]
    X[integer_columns] = X[integer_columns].astype("int64")
    return np.asarray(model.predict(X))


# ---------------- checks ----------------

def check_feature_drift(train, live):
    """PSI for each monitored column, comparing live data with training data from the same months."""
    reference = train[train["month"].isin(live["month"].unique())]
    rows = []
    for column in NUMERIC_FEATURES:
        rows.append({"check": f"Feature drift: {column}", "type": "feature drift",
                     "value": psi_numeric(reference[column], live[column]), "threshold": PSI_ALERT})
    rows.append({"check": "Feature drift: weather_main mix", "type": "feature drift",
                 "value": psi_categorical(reference["weather_main"], live["weather_main"]), "threshold": PSI_ALERT})
    result = pd.DataFrame(rows)
    result["status"] = np.where(result["value"] >= PSI_ALERT, "ALERT", "PASS")
    logger.info("Feature drift checked for %d columns (reference: %d training hours from months %s)",
                len(result), len(reference), sorted(int(m) for m in live["month"].unique()))
    return result


def check_error_drift(model, test, live):
    """Monthly MAE on live data compared with the MAE on the 2017 test year."""
    baseline = mean_absolute_error(test["traffic_volume"], predict(model, test))
    live = live.assign(predicted=predict(model, live))
    live["abs_error"] = (live["traffic_volume"] - live["predicted"]).abs()
    monthly = live.groupby(live["date_time"].dt.to_period("M"))["abs_error"].mean()
    result = pd.DataFrame({"check": [f"Error drift: {m}" for m in monthly.index.astype(str)],
                           "type": "prediction error drift", "value": monthly.values,
                           "threshold": baseline * ERROR_RATIO_ALERT})
    result["status"] = np.where(result["value"] > result["threshold"], "ALERT", "PASS")
    worst_days = (live.groupby(live["date_time"].dt.date)
                  .agg(MAE=("abs_error", "mean"), actual_avg=("traffic_volume", "mean"),
                       predicted_avg=("predicted", "mean"), weather=("weather_main", lambda s: s.mode()[0]))
                  .sort_values("MAE", ascending=False).head(5).round(0))
    logger.info("Error drift: baseline MAE (2017 test) = %.1f, alert threshold = %.1f",
                baseline, baseline * ERROR_RATIO_ALERT)
    return result, baseline, worst_days


def run_monitoring(live=None, label="2018 live data", save=True):
    """Run all checks; returns a dictionary with the results and the overall PASS / ALERT status."""
    df = common.load_data()
    train, test, default_live = common.time_split(df)
    live = default_live if live is None else live
    model = load_production_model()

    feature_drift = check_feature_drift(train, live)
    error_drift, baseline, worst_days = check_error_drift(model, test, live)
    results = pd.concat([feature_drift, error_drift], ignore_index=True)
    results["value"] = results["value"].round(3)
    results["threshold"] = results["threshold"].round(3)

    for _, row in results[results["status"] == "ALERT"].iterrows():
        logger.warning("ALERT - %s: value %.3f exceeds threshold %.3f (requires investigation)",
                       row["check"], row["value"], row["threshold"])
    overall = "ALERT" if (results["status"] == "ALERT").any() else "PASS"
    n_alerts = int((results["status"] == "ALERT").sum())
    if overall == "ALERT":
        logger.warning("Overall monitoring status for %s: ALERT (%d of %d checks need investigation)",
                       label, n_alerts, len(results))
    else:
        logger.info("Overall monitoring status for %s: PASS (all %d checks normal)", label, len(results))

    output = {"label": label, "overall": overall, "results": results, "baseline_mae": baseline,
              "worst_days": worst_days, "n_alerts": n_alerts}
    if save:
        save_outputs(output)
    return output


# ---------------- outputs ----------------

def save_outputs(output):
    MONITOR_DIR.mkdir(exist_ok=True)
    results = output["results"]
    results.to_csv(MONITOR_DIR / "monitoring_results.csv", index=False)

    colours = {"PASS": "#00b894", "ALERT": "#e5484d"}
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={"width_ratios": [1, 1.4]})
    fd = results[results["type"] == "feature drift"]
    labels = [c.replace("Feature drift: ", "") for c in fd["check"]]
    axes[0].barh(labels, fd["value"], color=[colours[s] for s in fd["status"]])
    axes[0].axvline(PSI_ALERT, color="#5c5c5c", linestyle="--", linewidth=1)
    axes[0].text(PSI_ALERT, len(fd) - 0.45, f" alert threshold {PSI_ALERT}", fontsize=8.5, color="#5c5c5c")
    for i, (value, status) in enumerate(zip(fd["value"], fd["status"])):
        axes[0].text(value + 0.005, i, f"{value:.3f}  {status}", va="center", fontsize=8.5)
    axes[0].set_xlim(0, max(fd["value"].max(), PSI_ALERT) * 1.45)
    axes[0].set_title("6.4 Feature drift (PSI, live vs training, same months)")
    axes[0].set_xlabel("PSI")

    ed = results[results["type"] == "prediction error drift"]
    months = [c.replace("Error drift: ", "") for c in ed["check"]]
    axes[1].plot(months, ed["value"], color="#257de0", linewidth=2, marker="o", zorder=2)
    axes[1].scatter([m for m, s in zip(months, ed["status"]) if s == "ALERT"],
                    ed.loc[ed["status"] == "ALERT", "value"], color=colours["ALERT"], s=90, zorder=3, label="ALERT")
    axes[1].axhline(output["baseline_mae"], color="#9c9c9c", linewidth=1.2, label=f"Baseline MAE 2017 ({output['baseline_mae']:.0f})")
    axes[1].axhline(output["baseline_mae"] * ERROR_RATIO_ALERT, color="#e5484d", linestyle="--", linewidth=1.2,
                    label=f"Alert threshold (+20% = {output['baseline_mae'] * ERROR_RATIO_ALERT:.0f})")
    axes[1].set_title("6.4 Prediction error drift (monthly MAE)")
    axes[1].set_ylabel("MAE (vehicles per hour)")
    axes[1].tick_params(axis="x", rotation=45)
    axes[1].legend(frameon=False, fontsize=8.5)
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    plt.suptitle(f"6.5 Monitoring status for {output['label']}: {output['overall']} "
                 f"({output['n_alerts']} of {len(results)} checks need investigation)",
                 color=colours[output["overall"]], fontsize=13, fontweight="bold", y=1.03)
    plt.tight_layout()
    plt.savefig(MONITOR_DIR / "monitoring_dashboard.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    rows_html = "".join(
        f"<tr><td>{r.check}</td><td>{r.type}</td><td>{r.value:,.3f}</td><td>{r.threshold:,.3f}</td>"
        f"<td style='background:{colours[r.status]};color:white;font-weight:bold'>{r.status}</td></tr>"
        for r in results.itertuples())
    worst_html = output["worst_days"].to_html(border=0)
    html = f"""<html><head><meta charset='utf-8'><title>Traffic model monitoring report</title>
<style>body{{font-family:Arial;margin:30px;color:#222}} table{{border-collapse:collapse;margin-bottom:20px}}
td,th{{border:1px solid #ccc;padding:6px 10px;text-align:left}} th{{background:#f0f0f0}}
.banner{{padding:14px;color:white;font-size:20px;font-weight:bold;background:{colours[output['overall']]}}}</style>
</head><body><h1>I-94 traffic model: monitoring report</h1>
<div class='banner'>Overall status: {output['overall']} &mdash; {output['n_alerts']} of {len(results)} checks
{'require investigation' if output['overall'] == 'ALERT' else 'normal'}</div>
<p>Data monitored: {output['label']}. Model: traffic-volume-model@production.
Baseline MAE (2017 test year): {output['baseline_mae']:.1f}. Rules: PSI &ge; {PSI_ALERT} or monthly MAE &gt;
{ERROR_RATIO_ALERT} &times; baseline = ALERT.</p>
<h2>Checks</h2><table><tr><th>Check</th><th>Type</th><th>Value</th><th>Threshold</th><th>Status</th></tr>{rows_html}</table>
<h2>Days with the largest errors</h2>{worst_html}
<img src='monitoring_dashboard.png' width='1000'></body></html>"""
    (MONITOR_DIR / "monitoring_report.html").write_text(html, encoding="utf-8")
    logger.info("Saved monitoring results, dashboard and HTML report to %s", MONITOR_DIR)


if __name__ == "__main__":
    common.setup_logging("monitoring")
    outcome = run_monitoring()
    logger.info("Monitoring finished: overall status %s", outcome["overall"])
