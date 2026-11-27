"""
common.py - shared settings and helper functions for all Part 3 notebooks and scripts.

Keeping these in one place means every model uses exactly the same data,
features, proxy label and train/test split.
"""

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

PART3_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PART3_DIR.parent
FEATURE_DATA = PROJECT_DIR / "part2_python" / "output" / "traffic_features.csv"
MODEL_DIR = PART3_DIR / "models"
FIG_DIR = PART3_DIR / "figures"
LOG_DIR = PART3_DIR / "logs"

RANDOM_STATE = 42

# weather types treated as severe for the proxy accident-risk label
SEVERE_WEATHER = ["Thunderstorm", "Squall", "Snow"]

# common feature set used by every supervised model (no traffic_volume or
# congestion_category, because those are used to build the targets)
TIME_FEATURES = ["hour", "day_of_week", "month", "is_weekend", "is_holiday",
                 "hour_sin", "hour_cos", "dow_sin", "dow_cos"]
WEATHER_FEATURES = ["wx_Clear", "wx_Clouds", "wx_Drizzle", "wx_Fog", "wx_Haze", "wx_Mist",
                    "wx_Rain", "wx_Smoke", "wx_Snow", "wx_Squall", "wx_Thunderstorm",
                    "is_rain", "is_snow", "is_severe_weather", "is_low_visibility",
                    "temp_scaled", "rain_scaled", "snow_scaled", "clouds_scaled"]
FEATURES = TIME_FEATURES + WEATHER_FEATURES

# time-based split: learn from the past, test on the future
TRAIN_END = "2016-12-31 23:00:00"    # train: Oct 2012 - Dec 2016
TEST_END = "2017-12-31 23:00:00"     # test : Jan 2017 - Dec 2017
                                     # 2018 : kept back as "new live data" for monitoring (Task 6)


def setup_logging(log_name):
    """Log to the console and to logs/<log_name>.log. Call once at the top of each notebook or script."""
    LOG_DIR.mkdir(exist_ok=True)
    formatter = logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
                                  datefmt="%Y-%m-%d %H:%M:%S")
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    file_handler = logging.FileHandler(LOG_DIR / f"{log_name}.log", mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()
    root.addHandler(console)
    root.addHandler(file_handler)
    for noisy in ["matplotlib", "PIL", "urllib3", "alembic", "mlflow", "git"]:
        logging.getLogger(noisy).setLevel(logging.WARNING)


def load_data():
    """Load the Part 2 feature dataset and add the proxy accident-risk label."""
    if not FEATURE_DATA.exists():
        raise FileNotFoundError(f"{FEATURE_DATA} not found. Run part2_python/run_pipeline.py first.")
    df = pd.read_csv(FEATURE_DATA, parse_dates=["date_time"])
    logger.info("Loaded feature data: %d rows, %d columns", df.shape[0], df.shape[1])
    df = add_proxy_label(df)
    return df


def add_proxy_label(df):
    """Proxy accident-risk label exactly as defined in the capstone brief."""
    df = df.copy()
    high_congestion = df["congestion_category"].isin(["High", "Severe"])
    risky_weather = df["weather_main"].isin(SEVERE_WEATHER) | (df["is_low_visibility"] == 1)
    df["high_risk"] = (high_congestion & risky_weather).astype(int)
    logger.info("Created proxy label high_risk: %d of %d hours (%.1f%%) are high risk",
                df["high_risk"].sum(), len(df), df["high_risk"].mean() * 100)
    return df


def time_split(df):
    """Split by date: train (2012-2016), test (2017) and live (2018)."""
    train = df[df["date_time"] <= TRAIN_END]
    test = df[(df["date_time"] > TRAIN_END) & (df["date_time"] <= TEST_END)]
    live = df[df["date_time"] > TEST_END]
    logger.info("Time-based split: train %d rows (to %s), test %d rows (2017), live %d rows (2018)",
                len(train), TRAIN_END[:10], len(test), len(live))
    return train, test, live
