"""
pipeline.py - Task 1: load, validate and clean the raw traffic data.

Steps (each step writes its own log message):
    1. Load the raw CSV file
    2. Validate the schema (all expected columns present)
    3. Standardise inconsistent categorical values
    4. Parse and validate the date_time column
    5. Remove exact duplicate rows
    6. Keep one row per hour (hours with several weather rows)
    7. Detect impossible values (0 K temperature, rainfall > 9,000 mm)
    8. Impute the impossible values with the monthly median
    9. Save the cleaned data

This module does not set up any logging handlers. Logging is configured
in the entry script (run_pipeline.py).
"""

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

EXPECTED_COLUMNS = [
    "holiday", "temp", "rain_1h", "snow_1h", "clouds_all",
    "weather_main", "weather_description", "date_time", "traffic_volume",
]

MAX_RAIN_MM = 9000      # rainfall above this in one hour is not physically plausible
MIN_TEMP_K = 0          # 0 Kelvin is impossible for a real air temperature


def load_raw_data(file_path):
    """Load the raw CSV file. Raises an error if the file cannot be read."""
    file_path = Path(file_path)
    try:
        # keep_default_na=False so that the text "None" in the holiday column
        # is kept as text here and cleaned later in a separate, logged step
        df = pd.read_csv(file_path, keep_default_na=False, na_values=[""])
    except FileNotFoundError:
        logger.error("Raw data file not found: %s", file_path, exc_info=True)
        raise
    except PermissionError:
        logger.error("No permission to read the file: %s", file_path, exc_info=True)
        raise
    except pd.errors.EmptyDataError:
        logger.error("The file is empty: %s", file_path, exc_info=True)
        raise
    except pd.errors.ParserError:
        logger.error("The file could not be parsed as CSV: %s", file_path, exc_info=True)
        raise

    logger.info("Loaded raw data from %s: %d rows, %d columns", file_path.name, df.shape[0], df.shape[1])
    return df


def validate_schema(df):
    """Check that all expected columns are present before any processing."""
    missing = []
    for column in EXPECTED_COLUMNS:
        if column not in df.columns:
            missing.append(column)

    if missing:
        raise ValueError(f"Schema validation failed, missing columns: {missing}")

    extra = [column for column in df.columns if column not in EXPECTED_COLUMNS]
    if extra:
        logger.warning("Schema check: %d unexpected column(s) found and kept: %s", len(extra), extra)

    logger.info("Schema validation passed: all %d expected columns are present", len(EXPECTED_COLUMNS))
    return df


def standardise_categories(df):
    """Make text values consistent (spaces, capital letters, placeholder values)."""
    df = df.copy()

    # weather_main: remove extra spaces and use Title Case (e.g. "Clouds")
    cleaned = df["weather_main"].str.strip().str.title()
    changed = (cleaned != df["weather_main"]).sum()
    df["weather_main"] = cleaned
    if changed > 0:
        logger.warning("Standardised weather_main: %d rows modified (extra spaces or inconsistent capitals)", changed)
    else:
        logger.info("Checked weather_main: no inconsistent values found")

    # weather_description: remove extra spaces and use lower case
    # (the raw data has both "Sky is Clear" and "sky is clear", and "SQUALLS")
    cleaned = df["weather_description"].str.strip().str.lower()
    changed = (cleaned != df["weather_description"]).sum()
    df["weather_description"] = cleaned
    if changed > 0:
        logger.warning("Standardised weather_description: %d rows modified (inconsistent capitals, e.g. 'Sky is Clear' -> 'sky is clear')", changed)
    else:
        logger.info("Checked weather_description: no inconsistent values found")

    # holiday: the text "None" means "not a holiday", so it is replaced with a missing value
    df["holiday"] = df["holiday"].str.strip()
    is_none_text = df["holiday"] == "None"
    df.loc[is_none_text, "holiday"] = pd.NA
    if is_none_text.sum() > 0:
        logger.warning("Standardised holiday: %d rows modified (placeholder text 'None' replaced with missing value)", is_none_text.sum())

    return df


def parse_datetime(df):
    """Convert date_time to a datetime type and drop rows that cannot be parsed."""
    df = df.copy()
    df["date_time"] = pd.to_datetime(df["date_time"], format="%Y-%m-%d %H:%M:%S", errors="coerce")

    invalid = df["date_time"].isna()
    if invalid.sum() > 0:
        df = df[~invalid]
        logger.warning("Dropped %d rows with an invalid or missing date_time", invalid.sum())

    logger.info("Parsed date_time: range %s to %s", df["date_time"].min(), df["date_time"].max())
    return df


def remove_exact_duplicates(df):
    """Remove rows that are exactly the same in every column."""
    before = len(df)
    df = df.drop_duplicates()
    removed = before - len(df)
    if removed > 0:
        logger.warning("Dropped %d exact duplicate rows", removed)
    else:
        logger.info("Checked for exact duplicates: none found")
    return df


def keep_one_row_per_hour(df):
    """
    Some hours have more than one weather row (e.g. Rain and Mist) with the same
    traffic_volume. Only the first row of each hour is kept, but all weather
    types of that hour are saved in a new column 'weather_all' (e.g. "Mist|Rain"),
    so that no weather information is lost for feature engineering.
    """
    df = df.sort_values("date_time", kind="stable").copy()   # stable sort keeps the original row order within each hour

    all_weather = df.groupby("date_time")["weather_main"].agg(lambda values: "|".join(sorted(set(values))))

    before = len(df)
    df = df.drop_duplicates(subset="date_time", keep="first")
    df = df.merge(all_weather.rename("weather_all"), left_on="date_time", right_index=True)
    removed = before - len(df)

    if removed > 0:
        logger.warning("Dropped %d rows that repeated an existing hour (hours with several weather rows); weather types kept in 'weather_all'", removed)
    else:
        logger.info("Checked for repeated hours: none found")

    return df.reset_index(drop=True)


def flag_impossible_values(df):
    """Replace physically impossible readings with missing values so they can be imputed."""
    df = df.copy()

    bad_temp = df["temp"] <= MIN_TEMP_K
    df.loc[bad_temp, "temp"] = float("nan")
    if bad_temp.sum() > 0:
        logger.warning("Flagged %d rows with temp = 0 K as invalid (impossible sensor reading)", bad_temp.sum())

    bad_rain = df["rain_1h"] > MAX_RAIN_MM
    df.loc[bad_rain, "rain_1h"] = float("nan")
    if bad_rain.sum() > 0:
        logger.warning("Flagged %d rows with rain_1h > %d mm as invalid (not physically plausible)", bad_rain.sum(), MAX_RAIN_MM)

    # range checks for the other numeric columns
    checks = [
        ("snow_1h", df["snow_1h"] < 0),
        ("clouds_all", (df["clouds_all"] < 0) | (df["clouds_all"] > 100)),
        ("traffic_volume", df["traffic_volume"] < 0),
    ]
    for column, is_bad in checks:
        if is_bad.sum() > 0:
            df.loc[is_bad, column] = float("nan")
            logger.warning("Flagged %d rows with out-of-range %s values as invalid", is_bad.sum(), column)
        else:
            logger.info("Range check passed for %s: no invalid values", column)

    return df


def impute_by_month(df, column):
    """
    Fill missing values in a column with the median of the SAME calendar month
    (e.g. a bad January temperature is filled with the January median),
    instead of using one global median for the whole dataset.
    """
    df = df.copy()
    missing_before = df[column].isna().sum()
    if missing_before == 0:
        logger.info("No missing values to impute in %s", column)
        return df

    month = df["date_time"].dt.month
    filled = 0
    for m in sorted(month.unique()):
        in_month = month == m
        to_fill = in_month & df[column].isna()
        if to_fill.sum() == 0:
            continue
        month_median = df.loc[in_month, column].median()
        df.loc[to_fill, column] = month_median
        filled += to_fill.sum()
        logger.debug("Imputed %d %s values in month %d with monthly median %.2f", to_fill.sum(), column, m, month_median)

    logger.warning("Imputed %d missing %s values using the median of the same month", filled, column)
    return df


def save_clean_data(df, output_path):
    """Save the cleaned data to CSV."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info("Saved cleaned data to %s: %d rows, %d columns", output_path, df.shape[0], df.shape[1])


def run_pipeline(input_path, output_path):
    """Run all cleaning steps in order and return the cleaned DataFrame."""
    df = load_raw_data(input_path)
    df = validate_schema(df)
    df = standardise_categories(df)
    df = parse_datetime(df)
    df = remove_exact_duplicates(df)
    df = keep_one_row_per_hour(df)
    df = flag_impossible_values(df)
    for column in ["temp", "rain_1h"]:
        df = impute_by_month(df, column)
    save_clean_data(df, output_path)
    return df
