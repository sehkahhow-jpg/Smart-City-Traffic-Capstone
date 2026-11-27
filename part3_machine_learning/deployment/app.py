"""
app.py - Task 6.3: FastAPI deployment mock-up.

Serves the production traffic model from the MLflow Model Registry
(models:/traffic-volume-model@production), the proxy risk classifier from
Task 1 and the Task 5 recommendation engine.

Endpoints:
    GET  /health      - check that the service and models are loaded
    POST /predict     - predicted traffic, congestion level and proxy risk for one hour
    POST /recommend   - travel-time recommendation (Task 5 engine)
    GET  /docs        - interactive test page created automatically by FastAPI

How to run (from the part3_machine_learning/deployment folder):
    python -m uvicorn app:app --port 8000
Then open http://127.0.0.1:8000/docs in a browser.
"""

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Literal, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

PART3_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PART3_DIR))
sys.path.insert(0, str(PART3_DIR / "recommendation_system"))
import common  # noqa: E402
from recommendation_engine import TravelRecommender, WEATHER_ONE_HOT  # noqa: E402

common.setup_logging("api")
logging.getLogger("mlflow").setLevel(logging.ERROR)
logger = logging.getLogger("traffic_api")

# ---------------- load everything once when the service starts ----------------
recommender = TravelRecommender()                 # also loads the production traffic model
traffic_model = recommender.model
risk_model = joblib.load(common.MODEL_DIR / "risk_classifier_rf_v1.joblib")
data = recommender.data
Q1, Q2, Q3 = np.percentile(data["traffic_volume"], [25, 50, 75])
TEMP_MIN, TEMP_MAX = data["temp"].min(), data["temp"].max()      # same min-max scaling as Part 2
DECIMAL_COLUMNS = ["hour_sin", "hour_cos", "dow_sin", "dow_cos",
                   "temp_scaled", "rain_scaled", "snow_scaled", "clouds_scaled"]
logger.info("API ready: traffic model %s, risk model risk_classifier_rf_v1.joblib", recommender.model_source)

app = FastAPI(title="I-94 Traffic Intelligence API",
              description="Deployment mock-up for the Smart City Traffic Intelligence capstone. "
                          "Risk outputs use a documented proxy label, not real accident data.",
              version="1.0")

WeatherType = Literal["Clear", "Cloudy", "Rain", "Snow", "Low visibility"]


class PredictRequest(BaseModel):
    date_time: str = Field(..., examples=["2026-12-01 08:00"], description="Format YYYY-MM-DD HH:MM")
    weather: WeatherType = Field(..., examples=["Rain"])
    temp_c: Optional[float] = Field(None, ge=-40, le=45, examples=[2.0],
                                    description="Temperature in °C (optional; typical value used if empty)")
    is_holiday: bool = Field(False, description="True if the date is a public holiday")


class RecommendRequest(BaseModel):
    day_type: Literal["weekday", "weekend", "holiday"] = Field(..., examples=["weekday"])
    weather: WeatherType = Field(..., examples=["Clear"])
    earliest: int = Field(..., ge=0, le=23, examples=[6])
    latest: int = Field(..., ge=0, le=23, examples=[12])


def build_features(when, weather, temp_c, is_holiday):
    """One model input row with the same features as the Task 1 models."""
    typical = recommender.typical_weather.loc[weather]
    row = pd.DataFrame(0.0, index=[0], columns=common.FEATURES)
    row["hour"] = when.hour
    row["day_of_week"] = when.weekday()
    row["month"] = when.month
    row["is_weekend"] = 1 if when.weekday() >= 5 else 0
    row["is_holiday"] = 1 if is_holiday else 0
    row["hour_sin"] = np.sin(2 * np.pi * when.hour / 24)
    row["hour_cos"] = np.cos(2 * np.pi * when.hour / 24)
    row["dow_sin"] = np.sin(2 * np.pi * when.weekday() / 7)
    row["dow_cos"] = np.cos(2 * np.pi * when.weekday() / 7)
    row[WEATHER_ONE_HOT[weather]] = 1
    row["is_rain"] = 1 if weather == "Rain" else 0
    row["is_snow"] = 1 if weather == "Snow" else 0
    row["is_severe_weather"] = 1 if weather == "Snow" else 0
    row["is_low_visibility"] = 1 if weather == "Low visibility" else 0
    if temp_c is None:
        row["temp_scaled"] = typical["temp_scaled"]
    else:
        row["temp_scaled"] = min(max((temp_c + 273.15 - TEMP_MIN) / (TEMP_MAX - TEMP_MIN), 0.0), 1.0)
    for column in ["rain_scaled", "snow_scaled", "clouds_scaled"]:
        row[column] = typical[column]
    integer_columns = [c for c in common.FEATURES if c not in DECIMAL_COLUMNS]
    row[integer_columns] = row[integer_columns].astype("int64")
    return row


def congestion_level(volume):
    if volume <= Q1:
        return "Low"
    if volume <= Q2:
        return "Medium"
    if volume <= Q3:
        return "High"
    return "Severe"


@app.get("/health")
def health():
    """Simple check used by monitoring tools to confirm the service is running."""
    logger.info("GET /health")
    return {"status": "ok", "traffic_model": recommender.model_source,
            "risk_model": "risk_classifier_rf_v1.joblib", "features": len(common.FEATURES)}


@app.post("/predict")
def predict(request: PredictRequest):
    """Predict traffic volume, congestion level and proxy risk for one hour."""
    try:
        when = datetime.strptime(request.date_time.strip(), "%Y-%m-%d %H:%M")
    except ValueError:
        logger.error("POST /predict rejected: invalid date_time '%s'", request.date_time)
        raise HTTPException(status_code=400, detail="date_time must use the format YYYY-MM-DD HH:MM, "
                                                    "for example 2026-12-01 08:00")
    features = build_features(when, request.weather, request.temp_c, request.is_holiday)
    volume = float(np.asarray(traffic_model.predict(features))[0])
    level = congestion_level(volume)
    risk_probability = float(risk_model.predict_proba(features)[0, 1])
    rule_risk = level in ["High", "Severe"] and request.weather in ["Snow", "Low visibility"]
    response = {
        "date_time": when.strftime("%Y-%m-%d %H:%M"), "day": when.strftime("%A"), "weather": request.weather,
        "predicted_traffic_volume": round(volume),
        "congestion_level": level,
        "proxy_risk_probability": round(risk_probability, 3),
        "proxy_high_risk": bool(risk_probability >= 0.5),
        "proxy_rule_check": bool(rule_risk),
        "model_version": recommender.model_source,
        "note": "Risk is a documented proxy (High/Severe congestion with severe or low-visibility weather), "
                "not a prediction of real accidents.",
    }
    logger.info("POST /predict %s %s -> %d vehicles (%s), risk %.2f", response["date_time"], request.weather,
                response["predicted_traffic_volume"], level, risk_probability)
    return response


@app.post("/recommend")
def recommend(request: RecommendRequest):
    """Recommend the best travel hour for a day type, weather and departure window."""
    try:
        result = recommender.recommend(request.day_type, request.weather, request.earliest, request.latest)
    except ValueError as error:
        logger.error("POST /recommend rejected: %s", error)
        raise HTTPException(status_code=400, detail=str(error))
    keys = ["day_type", "weather", "earliest", "latest", "best_hour", "second_hour", "avoid_hour",
            "best_predicted", "avoid_predicted", "best_historical", "saving_pct", "text"]
    logger.info("POST /recommend %s %s %02d-%02d -> best %02d:00", request.day_type, request.weather,
                request.earliest, request.latest, result["best_hour"])
    return {key: result[key] for key in keys}
