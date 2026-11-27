"""
traffic_queries.py - analysis functions used by the CLI app.

Each function takes the processed DataFrame and returns a result
(a dictionary or a DataFrame). The functions do not print anything;
printing is done by traffic_cli.py.
"""

import logging

import pandas as pd

logger = logging.getLogger(__name__)

DAY_TYPES = {"weekday": 0, "weekend": 1}


def load_processed_data(file_path):
    """Load the feature dataset created by run_pipeline.py."""
    df = pd.read_csv(file_path, parse_dates=["date_time"])
    logger.info("Loaded processed data from %s: %d rows, %d columns", file_path, df.shape[0], df.shape[1])
    return df


def query_datetime(df, when):
    """Return the record for one hour, or the nearest available hour if it is missing."""
    match = df[df["date_time"] == when]
    if len(match) > 0:
        return {"found": True, "row": match.iloc[0]}

    # find the closest hour that exists in the data
    nearest_index = (df["date_time"] - when).abs().idxmin()
    return {"found": False, "row": df.loc[nearest_index]}


def hourly_profile(df, day_type):
    """Average traffic and share of Severe congestion for each hour, for weekdays or weekends."""
    subset = df[df["is_weekend"] == DAY_TYPES[day_type]]
    profile = subset.groupby("hour").agg(
        avg_traffic=("traffic_volume", "mean"),
        severe_share=("congestion_category", lambda values: (values == "Severe").mean() * 100),
        hours=("traffic_volume", "size"),
    )
    return profile


def busiest_periods(df, day_type, top_n=5):
    """The top_n busiest hours for weekdays or weekends."""
    return hourly_profile(df, day_type).sort_values("avg_traffic", ascending=False).head(top_n)


def compare_day_types(df):
    """Key figures for weekdays and weekends side by side."""
    results = {}
    for day_type in DAY_TYPES:
        profile = hourly_profile(df, day_type)
        subset = df[df["is_weekend"] == DAY_TYPES[day_type]]
        results[day_type] = {
            "avg_traffic": subset["traffic_volume"].mean(),
            "peak_hour": int(profile["avg_traffic"].idxmax()),
            "peak_traffic": profile["avg_traffic"].max(),
            "quietest_hour": int(profile["avg_traffic"].idxmin()),
            "quietest_traffic": profile["avg_traffic"].min(),
            "severe_share": (subset["congestion_category"] == "Severe").mean() * 100,
        }
    return results


def recommend_travel_time(df, day_type, start_hour, end_hour):
    """The hour with the lowest average traffic between start_hour and end_hour (inclusive)."""
    profile = hourly_profile(df, day_type)
    window = profile.loc[start_hour:end_hour]
    best_hour = int(window["avg_traffic"].idxmin())
    worst_hour = int(window["avg_traffic"].idxmax())
    return {
        "best_hour": best_hour,
        "best_traffic": window.loc[best_hour, "avg_traffic"],
        "worst_hour": worst_hour,
        "worst_traffic": window.loc[worst_hour, "avg_traffic"],
        "window": window,
    }


def weather_summary(df, weather):
    """Average traffic and share of Severe congestion for one weather type, compared with Clear."""
    def stats_for(name):
        subset = df[df["weather_main"] == name]
        return {
            "hours": len(subset),
            "avg_traffic": subset["traffic_volume"].mean(),
            "severe_share": (subset["congestion_category"] == "Severe").mean() * 100,
        }

    return {"selected": stats_for(weather), "clear": stats_for("Clear")}
