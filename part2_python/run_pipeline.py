"""
run_pipeline.py - entry script for Part 2.

This is the only script that sets up logging handlers. It writes log
messages to both the console and pipeline.log.

How to run (from the part2_python folder):
    python run_pipeline.py            normal run (INFO and above)
    python run_pipeline.py --debug    debug run (also shows DEBUG messages)
"""

import logging
import sys
from pathlib import Path

import pandas as pd

import feature_engineering
import pipeline
import visualizations

BASE_DIR = Path(__file__).resolve().parent
RAW_DATA = BASE_DIR.parent / "data" / "Metro_Interstate_Traffic_Volume.csv"
CLEAN_DATA = BASE_DIR / "output" / "traffic_clean.csv"
FEATURE_DATA = BASE_DIR / "output" / "traffic_features.csv"
LOG_FILE = BASE_DIR / "pipeline.log"
FIG_DIR = BASE_DIR / "figures"

logger = logging.getLogger(__name__)


def setup_logging(debug=False):
    """Send log messages to the console and to pipeline.log with the same format."""
    level = logging.DEBUG if debug else logging.INFO
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)

    root = logging.getLogger()
    root.setLevel(level)
    root.handlers.clear()
    root.addHandler(console_handler)
    root.addHandler(file_handler)


def main():
    debug = "--debug" in sys.argv
    setup_logging(debug)
    logger.info("Pipeline started (debug mode: %s)", debug)

    try:
        clean_df = pipeline.run_pipeline(RAW_DATA, CLEAN_DATA)
        feature_df = feature_engineering.run_feature_engineering(clean_df, FEATURE_DATA)
        visualizations.run_visualizations(feature_df, FIG_DIR)
    except (FileNotFoundError, PermissionError, ValueError, KeyError,
            pd.errors.EmptyDataError, pd.errors.ParserError, OSError) as error:
        logger.error("Pipeline stopped and could not complete: %s", error, exc_info=True)
        sys.exit(1)

    logger.info("Pipeline finished successfully")


if __name__ == "__main__":
    main()
