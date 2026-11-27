"""
traffic_cli.py - Task 4: menu-based command-line app for the processed traffic data.

How to run (from the part2_python folder):
    python mini_app/traffic_cli.py

Run run_pipeline.py first, so that output/traffic_features.csv exists.

This is the entry script of the app, so it is the only place where logging
handlers are set up. Log messages go to mini_app/app.log, and WARNING/ERROR
messages are also shown on the console. print() is only used for the answers
that the user reads.
"""

import logging
import sys
from datetime import datetime
from pathlib import Path

import traffic_queries as tq

APP_DIR = Path(__file__).resolve().parent
DATA_FILE = APP_DIR.parent / "output" / "traffic_features.csv"
LOG_FILE = APP_DIR / "app.log"

logger = logging.getLogger(__name__)

MENU = """
=========== I-94 Traffic Analytics ===========
1. Query traffic at a date and time
2. Show busiest periods
3. Compare weekday vs weekend
4. Recommend a travel time
5. Traffic by weather
0. Exit
==============================================="""


def setup_logging():
    """All messages (INFO and above) go to app.log; WARNING and ERROR are also shown on screen."""
    formatter = logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
                                  datefmt="%Y-%m-%d %H:%M:%S")
    file_handler = logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.WARNING)
    console_handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()
    root.addHandler(file_handler)
    root.addHandler(console_handler)


# ---------------- input helpers (keep asking until the input is valid) ----------------

def ask_datetime():
    while True:
        text = input("Enter date and time (YYYY-MM-DD HH:MM), e.g. 2017-06-15 08:00: ").strip()
        try:
            return datetime.strptime(text, "%Y-%m-%d %H:%M")
        except ValueError:
            logger.error("Invalid date/time input: '%s' (expected format YYYY-MM-DD HH:MM)", text)
            print("Please try again.")


def ask_day_type():
    while True:
        text = input("Day type (weekday/weekend): ").strip().lower()
        if text in tq.DAY_TYPES:
            return text
        logger.error("Invalid day type input: '%s' (expected 'weekday' or 'weekend')", text)
        print("Please try again.")


def ask_hour(prompt, lowest=0, highest=23):
    while True:
        text = input(prompt).strip()
        try:
            hour = int(text)
        except ValueError:
            logger.error("Invalid hour input: '%s' (expected a whole number from %d to %d)", text, lowest, highest)
            print("Please try again.")
            continue
        if lowest <= hour <= highest:
            return hour
        logger.error("Hour out of range: %d (expected %d to %d)", hour, lowest, highest)
        print("Please try again.")


def ask_weather(options):
    for number, name in enumerate(options, start=1):
        print(f"  {number}. {name}")
    while True:
        text = input("Choose a weather type (number): ").strip()
        if text.isdigit() and 1 <= int(text) <= len(options):
            return options[int(text) - 1]
        logger.error("Invalid weather choice: '%s' (expected a number from 1 to %d)", text, len(options))
        print("Please try again.")


# ---------------- commands ----------------

def command_query(df):
    when = ask_datetime()
    logger.info("Command invoked: query (date_time=%s)", when)
    result = tq.query_datetime(df, when)
    row = result["row"]
    if not result["found"]:
        print(f"\nNo record for {when:%Y-%m-%d %H:%M} (the data has gaps). Nearest available hour is shown.")
    print(f"\nDate and time : {row['date_time']:%Y-%m-%d %H:%M} ({row['date_time']:%A})")
    print(f"Traffic volume: {row['traffic_volume']:,} vehicles")
    print(f"Congestion    : {row['congestion_category']}")
    print(f"Weather       : {row['weather_main']} ({row['weather_description']}), {row['temp_c']:.1f} °C")
    if row["is_holiday"] == 1:
        print(f"Holiday       : {row['holiday_name']}")


def command_busiest(df):
    day_type = ask_day_type()
    logger.info("Command invoked: busiest (day_type=%s)", day_type)
    top = tq.busiest_periods(df, day_type)
    print(f"\nTop {len(top)} busiest hours on {day_type}s:")
    print("  Hour    Avg vehicles   % Severe")
    for hour, values in top.iterrows():
        print(f"  {hour:02d}:00   {values['avg_traffic']:>10,.0f}   {values['severe_share']:>7.0f}%")


def command_compare(df):
    logger.info("Command invoked: compare (no arguments)")
    result = tq.compare_day_types(df)
    wd, we = result["weekday"], result["weekend"]
    print(f"\n{'':22}{'Weekday':>12}{'Weekend':>12}")
    print(f"{'Average traffic':22}{wd['avg_traffic']:>12,.0f}{we['avg_traffic']:>12,.0f}")
    print(f"{'Peak hour':22}{str(wd['peak_hour']).zfill(2) + ':00':>12}{str(we['peak_hour']).zfill(2) + ':00':>12}")
    print(f"{'Peak traffic':22}{wd['peak_traffic']:>12,.0f}{we['peak_traffic']:>12,.0f}")
    print(f"{'Quietest hour':22}{str(wd['quietest_hour']).zfill(2) + ':00':>12}{str(we['quietest_hour']).zfill(2) + ':00':>12}")
    print(f"{'% hours Severe':22}{wd['severe_share']:>11.1f}%{we['severe_share']:>11.1f}%")
    difference = (wd["avg_traffic"] - we["avg_traffic"]) / we["avg_traffic"] * 100
    print(f"\nWeekdays carry {difference:.0f}% more traffic per hour than weekends on average.")


def command_recommend(df):
    day_type = ask_day_type()
    start = ask_hour("Earliest hour you can leave (0-23): ")
    end = ask_hour(f"Latest hour you can leave ({start}-23): ", lowest=start)
    logger.info("Command invoked: recommend (day_type=%s, start_hour=%d, end_hour=%d)", day_type, start, end)
    result = tq.recommend_travel_time(df, day_type, start, end)
    best, worst = result["best_hour"], result["worst_hour"]
    print(f"\nFor a {day_type} journey, consider travelling between {best:02d}:00 and {best + 1:02d}:00, "
          f"when historical traffic is typically lowest in your window (about {result['best_traffic']:,.0f} vehicles per hour).")
    if worst != best:
        saving = (1 - result["best_traffic"] / result["worst_traffic"]) * 100
        print(f"Avoid {worst:02d}:00 if possible (about {result['worst_traffic']:,.0f} vehicles per hour). "
              f"The recommended time has about {saving:.0f}% less traffic.")


def command_weather(df):
    options = sorted(df["weather_main"].unique())
    weather = ask_weather(options)
    logger.info("Command invoked: weather (weather=%s)", weather)
    result = tq.weather_summary(df, weather)
    sel, clear = result["selected"], result["clear"]
    hour_word = "hour" if sel["hours"] == 1 else "hours"
    print(f"\n{weather}: {sel['hours']:,} {hour_word} in the data")
    print(f"  Average traffic : {sel['avg_traffic']:,.0f} vehicles per hour (Clear: {clear['avg_traffic']:,.0f})")
    print(f"  % hours Severe  : {sel['severe_share']:.1f}% (Clear: {clear['severe_share']:.1f}%)")
    if sel["hours"] < 100:
        print("  Note: fewer than 100 hours, so this result is not reliable.")
    print("  Note: weather differences are small and partly caused by time of day (see Part 1 Task 3).")


COMMANDS = {"1": command_query, "2": command_busiest, "3": command_compare,
            "4": command_recommend, "5": command_weather}


def main():
    setup_logging()
    logger.info("App started")
    try:
        df = tq.load_processed_data(DATA_FILE)
    except FileNotFoundError:
        logger.error("Processed data not found at %s. Run 'python run_pipeline.py' first.", DATA_FILE)
        sys.exit(1)

    while True:
        print(MENU)
        choice = input("Choose an option: ").strip()
        if choice == "0":
            logger.info("App closed by user")
            print("Goodbye!")
            break
        if choice in COMMANDS:
            COMMANDS[choice](df)
        else:
            logger.error("Invalid menu option: '%s' (expected 0 to 5)", choice)
            print("Please choose a number from 0 to 5.")


if __name__ == "__main__":
    main()
