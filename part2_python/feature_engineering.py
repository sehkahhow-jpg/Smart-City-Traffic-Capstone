"""
feature_engineering.py - Task 2: create ML-ready features from the cleaned data.

Features created:
    Time      : hour, day_of_week (0 = Monday), month, year, is_weekend,
                holiday_name / is_holiday (whole day, not only 00:00)
    Cyclical  : hour_sin, hour_cos, dow_sin, dow_cos
                (so that 23:00 is close to 00:00 and Sunday is close to Monday)
    Weather   : one-hot encoding of weather_main (wx_Clear, wx_Clouds, ...)
                is_rain, is_snow, is_severe_weather, is_low_visibility, temp_c
    Scaled    : temp_scaled, rain_scaled, snow_scaled, clouds_scaled (min-max, 0 to 1)

Target - congestion_category (data-driven, based on quartiles of traffic_volume):
    Low    : traffic_volume <= Q1
    Medium : Q1 < traffic_volume <= Q2 (median)
    High   : Q2 < traffic_volume <= Q3
    Severe : traffic_volume > Q3
Quartiles are used so that each category holds about 25% of the hours, which
gives a balanced target and adapts to the data instead of using fixed limits.
The same rule is used for the proxy accident-risk label in Part 3.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

SEVERE_WEATHER = ["Thunderstorm", "Squall", "Snow"]
LOW_VISIBILITY_WEATHER = ["Fog", "Mist", "Haze", "Smoke"]
SCALE_COLUMNS = {"temp": "temp_scaled", "rain_1h": "rain_scaled",
                 "snow_1h": "snow_scaled", "clouds_all": "clouds_scaled"}


def add_time_features(df):
    """Hour, day of week, month, year, weekend flag and whole-day holiday flag."""
    df = df.copy()
    df["hour"] = df["date_time"].dt.hour
    df["day_of_week"] = df["date_time"].dt.dayofweek          # 0 = Monday, 6 = Sunday
    df["month"] = df["date_time"].dt.month
    df["year"] = df["date_time"].dt.year
    df["is_weekend"] = np.where(df["day_of_week"] >= 5, 1, 0)

    # the raw data only names the holiday at 00:00, so the name is copied
    # to every hour of the same date
    df["date"] = df["date_time"].dt.date
    holiday_by_date = df.dropna(subset=["holiday"]).groupby("date")["holiday"].first()
    df["holiday_name"] = df["date"].map(holiday_by_date)
    df["is_holiday"] = df["holiday_name"].notna().astype(int)
    logger.info("Added time features; holiday flag extended to whole day: %d holiday hours (was %d)",
                df["is_holiday"].sum(), df["holiday"].notna().sum())
    df = df.drop(columns=["date"])
    return df


def add_cyclical_features(df):
    """Sine/cosine encoding so the model sees time as a circle."""
    df = df.copy()
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
    logger.info("Added cyclical encodings: hour_sin, hour_cos, dow_sin, dow_cos")
    return df


def add_weather_features(df):
    """One-hot encode weather_main and create derived weather indicators."""
    df = df.copy()

    dummies = pd.get_dummies(df["weather_main"], prefix="wx", dtype=int)
    df = pd.concat([df, dummies], axis=1)
    logger.info("One-hot encoded weather_main into %d columns", dummies.shape[1])

    # weather_all keeps every weather type of the hour (e.g. "Mist|Rain")
    all_weather = df["weather_all"].fillna(df["weather_main"])
    has_rain = all_weather.str.contains("Rain|Drizzle|Thunderstorm")
    has_snow = all_weather.str.contains("Snow")

    df["is_rain"] = np.where(has_rain | (df["rain_1h"] > 0), 1, 0)
    df["is_snow"] = np.where(has_snow | (df["snow_1h"] > 0), 1, 0)
    df["is_severe_weather"] = np.where(all_weather.str.contains("|".join(SEVERE_WEATHER)), 1, 0)
    df["is_low_visibility"] = np.where(all_weather.str.contains("|".join(LOW_VISIBILITY_WEATHER)), 1, 0)
    df["temp_c"] = (df["temp"] - 273.15).round(2)

    logger.info("Added weather indicators: is_rain=%d, is_snow=%d, is_severe_weather=%d, is_low_visibility=%d hours",
                df["is_rain"].sum(), df["is_snow"].sum(), df["is_severe_weather"].sum(), df["is_low_visibility"].sum())
    return df


def add_scaled_features(df):
    """Min-max scaling to the range 0 to 1."""
    df = df.copy()
    for column, new_column in SCALE_COLUMNS.items():
        values = df[column].to_numpy(dtype=float)
        col_min, col_max = np.min(values), np.max(values)
        logger.debug("Min-max scaling %s: min=%.2f, max=%.2f", column, col_min, col_max)
        if col_max == col_min:
            df[new_column] = 0.0
            logger.warning("Column %s has a constant value, scaled column set to 0", column)
        else:
            df[new_column] = (values - col_min) / (col_max - col_min)
    logger.info("Added min-max scaled columns: %s", list(SCALE_COLUMNS.values()))
    return df


def add_congestion_category(df):
    """Data-driven congestion target based on the quartiles of traffic_volume."""
    df = df.copy()
    q1, q2, q3 = np.percentile(df["traffic_volume"], [25, 50, 75])
    logger.debug("Congestion quartile thresholds: Q1=%.1f, Q2=%.1f, Q3=%.1f", q1, q2, q3)

    volume = df["traffic_volume"]
    conditions = [volume <= q1, volume <= q2, volume <= q3]
    df["congestion_category"] = np.select(conditions, ["Low", "Medium", "High"], default="Severe")

    counts = df["congestion_category"].value_counts()
    logger.info("Added congestion_category: Low=%d, Medium=%d, High=%d, Severe=%d",
                counts.get("Low", 0), counts.get("Medium", 0), counts.get("High", 0), counts.get("Severe", 0))
    return df


def run_feature_engineering(df, output_path):
    """Run all feature steps, log the shape before and after, and save the result."""
    df = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df["date_time"]):
        df["date_time"] = pd.to_datetime(df["date_time"])

    logger.info("Feature engineering started: dataset shape %d rows x %d columns", df.shape[0], df.shape[1])
    df = add_time_features(df)
    df = add_cyclical_features(df)
    df = add_weather_features(df)
    df = add_scaled_features(df)
    df = add_congestion_category(df)
    logger.info("Feature engineering finished: dataset shape %d rows x %d columns", df.shape[0], df.shape[1])

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info("Saved feature dataset to %s", output_path)
    return df
