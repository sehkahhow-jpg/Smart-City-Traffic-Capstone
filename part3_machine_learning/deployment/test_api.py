"""
test_api.py - sends example requests to the running API and saves the answers.

1. Start the API in one window:   python -m uvicorn app:app --port 8000
2. Run this in a second window:  python test_api.py

The answers are printed and saved to sample_responses.json as evidence that the
deployment works.
"""

import json
import logging
import urllib.error
import urllib.request
from pathlib import Path

BASE_URL = "http://127.0.0.1:8000"
OUTPUT = Path(__file__).resolve().parent / "sample_responses.json"

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
logger = logging.getLogger("test_api")


def call(method, path, body=None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    request = urllib.request.Request(BASE_URL + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:          # 400 / 422 answers for invalid input
        return error.code, json.loads(error.read())


TESTS = [
    ("GET", "/health", None),
    ("POST", "/predict", {"date_time": "2026-12-01 08:00", "weather": "Rain", "temp_c": 2}),
    ("POST", "/predict", {"date_time": "2026-12-01 16:00", "weather": "Snow", "temp_c": -8}),
    ("POST", "/predict", {"date_time": "2026-12-06 03:00", "weather": "Clear"}),
    ("POST", "/recommend", {"day_type": "weekday", "weather": "Clear", "earliest": 6, "latest": 12}),
    ("POST", "/predict", {"date_time": "01/12/2026 8am", "weather": "Rain"}),         # wrong date format
    ("POST", "/predict", {"date_time": "2026-12-01 08:00", "weather": "Sunny"}),      # unknown weather
]

if __name__ == "__main__":
    results = []
    try:
        for method, path, body in TESTS:
            status, answer = call(method, path, body)
            logger.info("%s %s -> HTTP %d", method, path, status)
            print(json.dumps(answer, indent=2)[:800], "\n")
            results.append({"request": f"{method} {path}", "body": body, "status": status, "response": answer})
    except urllib.error.URLError:
        logger.error("Cannot reach %s. Start the API first: python -m uvicorn app:app --port 8000", BASE_URL)
        raise SystemExit(1)
    OUTPUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info("Saved %d sample responses to %s", len(results), OUTPUT)
