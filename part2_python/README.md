# Part 2 – Python Data Pipeline, Feature Engineering, Visualisation and CLI App

This part turns the raw Metro Interstate Traffic Volume CSV into a clean, ML-ready dataset
with a reproducible Python pipeline, creates charts of the main traffic patterns, and provides
a menu-based command-line app for querying the processed data.

## Folder structure

```
part2_python/
├── run_pipeline.py          Entry script: sets up logging, runs Tasks 1–3 in order
├── pipeline.py              Task 1: load, validate and clean the raw data
├── feature_engineering.py   Task 2: time, cyclical, weather and scaled features + congestion target
├── visualizations.py        Task 3: four Matplotlib charts
├── mini_app/
│   ├── traffic_cli.py       Task 4: menu-based CLI app (entry script of the app)
│   ├── traffic_queries.py   Calculations used by the app (no printing)
│   └── app.log              Sample log from an app session
├── output/
│   ├── traffic_clean.csv    Cleaned data (40,575 rows, one row per hour)
│   └── traffic_features.csv Feature dataset (40,575 rows x 42 columns), reused in Part 3
├── figures/                 fig1–fig4 PNG charts
├── pipeline.log             Sample log from a full pipeline run
├── requirements.txt
└── Part2_Report.docx        1–2 page methodology and findings report
```

## Requirements

Python 3.10 or later with pandas, NumPy and Matplotlib (all included in Anaconda):

```
pip install -r requirements.txt
```

## How to run

Open a terminal (e.g. Anaconda Prompt) in the `part2_python` folder.

1. Run the full pipeline (cleaning, feature engineering and charts):
   ```
   python run_pipeline.py
   ```
2. Optional – run in debug mode to also see DEBUG messages (monthly medians, scaling limits,
   congestion quartile thresholds):
   ```
   python run_pipeline.py --debug
   ```
3. Start the CLI app (needs `output/traffic_features.csv` from step 1):
   ```
   python mini_app/traffic_cli.py
   ```

The raw data is read from `../data/Metro_Interstate_Traffic_Volume.csv`. Paths are built from
the script location, so the scripts work from any folder and on Windows, macOS and Linux.

## Pipeline steps (Task 1)

| Step | Result on this dataset |
|---|---|
| Load CSV (specific exceptions, no bare `except`) | 48,204 rows, 9 columns |
| Validate schema before processing | All 9 expected columns present |
| Standardise categories | 1,730 `weather_description` values fixed (e.g. "Sky is Clear" -> "sky is clear"); 48,143 `holiday` "None" placeholders set to missing |
| Parse and validate `date_time` | No invalid values; Oct 2012 to Sep 2018 |
| Remove exact duplicates | 17 rows dropped |
| Keep one row per hour | 7,612 repeated-hour rows dropped; all weather types of the hour kept in `weather_all` |
| Impossible values | 10 temperatures of 0 K and 1 rainfall value above 9,000 mm flagged |
| Monthly median imputation (loop over months) | 10 `temp` and 1 `rain_1h` values filled with the median of the same month |

## Features (Task 2)

| Group | Columns |
|---|---|
| Time | `hour`, `day_of_week` (0 = Monday), `month`, `year`, `is_weekend`, `holiday_name`, `is_holiday` (whole day) |
| Cyclical | `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos` |
| Weather | one-hot `wx_<type>` (11 columns), `is_rain`, `is_snow`, `is_severe_weather` (Thunderstorm/Squall/Snow), `is_low_visibility` (Fog/Mist/Haze/Smoke), `temp_c` |
| Scaled (min-max 0–1) | `temp_scaled`, `rain_scaled`, `snow_scaled`, `clouds_scaled` |
| Target | `congestion_category`: Low (<= Q1 = 1,248.5), Medium (<= Q2 = 3,427), High (<= Q3 = 4,952), Severe (> Q3). Quartiles give four balanced classes of about 25% each |

## Logging

**Setup.** Every module creates its own logger with `logging.getLogger(__name__)`, so each log line
shows which module wrote it. Handlers are configured **only in the entry scripts**:

| Entry script | Handlers |
|---|---|
| `run_pipeline.py` | Console (`StreamHandler`) and `pipeline.log` (`FileHandler`, overwritten on each run) |
| `mini_app/traffic_cli.py` | `mini_app/app.log` (all INFO and above, appended) and console (WARNING and ERROR only, so log lines do not clutter the menu) |

**Format:** `timestamp | level | module | message`, for example:
```
2026-11-26 18:54:14 | WARNING  | pipeline | Dropped 17 exact duplicate rows
```

**How the levels are used:**

| Level | Used for | Example |
|---|---|---|
| DEBUG | Intermediate values, shown only with `--debug` | Monthly median used for imputation; quartile thresholds |
| INFO | Normal progress | Rows and columns loaded; dataset shape before/after features; each figure saved with its path; each CLI command with its inputs |
| WARNING | Rows dropped, modified or imputed (one message per step, with count and reason) | `Imputed 10 missing temp values using the median of the same month` |
| ERROR | A failure or invalid input, logged clearly | Missing data file (with `exc_info=True`, then exit with code 1); invalid date in the CLI (no traceback, the user is asked again) |

`print()` is used only in the CLI app, for the answers shown to the user.

## Visualisations (Task 3)

| Figure | Key finding |
|---|---|
| `fig1_hourly_weekday_weekend.png` | Weekdays have two commuter peaks (07:00 ≈ 6,061 and 16:00 ≈ 6,241 vehicles); weekends have no morning peak and a flat midday plateau (≈ 4,400) |
| `fig2_congestion_by_hour.png` | Severe congestion is concentrated in two windows: 65% of 07:00 hours and 70% of 16:00 hours are Severe; 03:00 is 100% Low |
| `fig3_traffic_by_weather.png` | Most weather types are within about ±400 vehicles of the overall average (3,291); weather has a small effect |
| `fig4_monthly_trend.png` | No long-term growth or decline; the Aug 2014 – Jun 2015 data gap is clearly visible |

## CLI app (Task 4)

| Option | Input | Output |
|---|---|---|
| 1. Query a date and time | `YYYY-MM-DD HH:MM` | Traffic, congestion category, weather and temperature (nearest hour if missing) |
| 2. Busiest periods | weekday / weekend | Top 5 hours with average traffic and % Severe |
| 3. Weekday vs weekend | – | Average, peak hour, quietest hour and % Severe side by side |
| 4. Recommend a travel time | day type, earliest and latest hour | Quietest hour in the window, as a plain-language recommendation |
| 5. Traffic by weather | weather type (numbered list) | Average traffic and % Severe compared with Clear weather |

Invalid input (wrong date format, text instead of a number, out-of-range hour, unknown option)
is logged as an ERROR, shown as a short message, and the question is asked again.
