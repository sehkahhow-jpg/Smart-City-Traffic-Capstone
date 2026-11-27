"""
recommendation_engine.py - Task 5: travel-time recommendation system for the I-94 corridor.

The dataset covers a single road, so the system recommends WHEN to travel,
not which route to take.

How a recommendation is made:
    1. Build one input row for every hour of the day for the chosen day type
       and weather, using the same features as the Task 1 models.
    2. Predict the traffic of every hour with the production model from the
       MLflow Model Registry (models:/traffic-volume-model@production).
    3. Within the user's departure window, pick the hour with the lowest
       predicted traffic (best), the next lowest (second choice) and the
       highest (hour to avoid).
    4. Add evidence from the real data (historical average, share of Severe
       congestion and proxy high-risk share for that day type, weather and hour).
    5. Write the result as a plain-language recommendation.

Example:
    from recommendation_engine import TravelRecommender
    recommender = TravelRecommender()
    result = recommender.recommend("weekday", "Rain", earliest=6, latest=12)
    print(result["text"])
"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common  # noqa: E402

logger = logging.getLogger(__name__)

DAY_TYPES = ["weekday", "weekend", "holiday"]
WEATHER_TYPES = ["Clear", "Cloudy", "Rain", "Snow", "Low visibility"]

# how each weather group from the user maps onto the original weather_main values
WEATHER_GROUPS = {"Clear": "Clear", "Clouds": "Cloudy", "Rain": "Rain", "Drizzle": "Rain",
                  "Thunderstorm": "Rain", "Squall": "Rain", "Snow": "Snow", "Fog": "Low visibility",
                  "Mist": "Low visibility", "Haze": "Low visibility", "Smoke": "Low visibility"}
# the one-hot column used when building the model input for each weather group
WEATHER_ONE_HOT = {"Clear": "wx_Clear", "Cloudy": "wx_Clouds", "Rain": "wx_Rain",
                   "Snow": "wx_Snow", "Low visibility": "wx_Mist"}
MLFLOW_DB = common.PART3_DIR / "mlflow" / "mlflow.db"
PRODUCTION_MODEL_URI = "models:/traffic-volume-model@production"


class TravelRecommender:
    """Loads the data and the production model once, then answers many requests."""

    def __init__(self):
        self.data = common.load_data()
        self.data["weather_group"] = self.data["weather_main"].map(WEATHER_GROUPS)
        self.data["day_type"] = np.where(self.data["is_holiday"] == 1, "holiday",
                                         np.where(self.data["is_weekend"] == 1, "weekend", "weekday"))
        self.typical_weather = self._typical_weather_values()
        self.history = self._historical_profile()
        self.model, self.model_source = self._load_model()

    # ---------------- set-up helpers ----------------

    def _typical_weather_values(self):
        """Typical month and weather readings for each weather group, taken from the data."""
        typical = self.data.groupby("weather_group").agg(
            month=("month", lambda s: int(s.mode()[0])),
            temp_scaled=("temp_scaled", "median"),
            rain_scaled=("rain_scaled", "median"),
            snow_scaled=("snow_scaled", "median"),
            clouds_scaled=("clouds_scaled", "median"),
        )
        logger.info("Computed typical weather conditions for %d weather groups", len(typical))
        return typical

    def _historical_profile(self):
        """Historical averages for every day type, weather group and hour."""
        history = self.data.groupby(["day_type", "weather_group", "hour"]).agg(
            hist_avg=("traffic_volume", "mean"),
            severe_share=("congestion_category", lambda s: (s == "Severe").mean() * 100),
            risk_share=("high_risk", "mean"),
            hours=("traffic_volume", "size"),
        )
        history["risk_share"] = history["risk_share"] * 100
        logger.info("Built historical profile: %d day type / weather / hour combinations", len(history))
        return history

    def _load_model(self):
        """Load the production model from MLflow, or the saved Task 1 model if MLflow is not available."""
        try:
            import mlflow
            logging.getLogger("mlflow").setLevel(logging.ERROR)
            mlflow.set_tracking_uri("sqlite:///" + MLFLOW_DB.as_posix())
            model = mlflow.pyfunc.load_model(PRODUCTION_MODEL_URI)
            logger.info("Loaded traffic model from MLflow registry: %s", PRODUCTION_MODEL_URI)
            return model, PRODUCTION_MODEL_URI
        except Exception as error:      # MLflow missing, registry empty or database locked
            import joblib
            fallback = common.MODEL_DIR / "traffic_regressor_gb_v1.joblib"
            logger.warning("Could not load %s (%s). Using saved model %s instead.",
                           PRODUCTION_MODEL_URI, error, fallback.name)
            return joblib.load(fallback), fallback.name

    # ---------------- prediction ----------------

    def _build_day(self, day_type, weather, day_of_week):
        """One feature row for each hour (0-23) of one day."""
        hours = np.arange(24)
        typical = self.typical_weather.loc[weather]
        rows = pd.DataFrame(0.0, index=hours, columns=common.FEATURES)
        rows["hour"] = hours
        rows["day_of_week"] = day_of_week
        rows["month"] = typical["month"]
        rows["is_weekend"] = 1 if day_type == "weekend" else 0
        rows["is_holiday"] = 1 if day_type == "holiday" else 0
        rows["hour_sin"] = np.sin(2 * np.pi * hours / 24)
        rows["hour_cos"] = np.cos(2 * np.pi * hours / 24)
        rows["dow_sin"] = np.sin(2 * np.pi * day_of_week / 7)
        rows["dow_cos"] = np.cos(2 * np.pi * day_of_week / 7)
        rows[WEATHER_ONE_HOT[weather]] = 1
        rows["is_rain"] = 1 if weather == "Rain" else 0
        rows["is_snow"] = 1 if weather == "Snow" else 0
        rows["is_severe_weather"] = 1 if weather == "Snow" else 0
        rows["is_low_visibility"] = 1 if weather == "Low visibility" else 0
        for column in ["temp_scaled", "rain_scaled", "snow_scaled", "clouds_scaled"]:
            rows[column] = typical[column]
        # the MLflow model checks column types: whole-number features must be integers
        decimal_columns = ["hour_sin", "hour_cos", "dow_sin", "dow_cos",
                           "temp_scaled", "rain_scaled", "snow_scaled", "clouds_scaled"]
        integer_columns = [c for c in common.FEATURES if c not in decimal_columns]
        rows[integer_columns] = rows[integer_columns].astype("int64")
        return rows

    def predict_day(self, day_type, weather):
        """Predicted traffic for every hour; weekdays and weekends are averaged over their days."""
        days = {"weekday": [0, 1, 2, 3, 4], "weekend": [5, 6], "holiday": [0]}[day_type]
        predictions = [np.asarray(self.model.predict(self._build_day(day_type, weather, d))) for d in days]
        return pd.Series(np.mean(predictions, axis=0), index=np.arange(24), name="predicted")

    # ---------------- recommendation ----------------

    def recommend(self, day_type, weather, earliest=0, latest=23):
        """Return the best travel window and a plain-language recommendation."""
        day_type = str(day_type).strip().lower()
        weather = str(weather).strip()
        weather = {w.lower(): w for w in WEATHER_TYPES}.get(weather.lower(), weather)
        if day_type not in DAY_TYPES:
            raise ValueError(f"day_type must be one of {DAY_TYPES}, got '{day_type}'")
        if weather not in WEATHER_TYPES:
            raise ValueError(f"weather must be one of {WEATHER_TYPES}, got '{weather}'")
        if not (0 <= earliest <= latest <= 23):
            raise ValueError(f"hours must satisfy 0 <= earliest <= latest <= 23, got {earliest} and {latest}")

        predicted = self.predict_day(day_type, weather)
        window = predicted.loc[earliest:latest].sort_values()
        best, worst = int(window.index[0]), int(window.index[-1])
        second = int(window.index[1]) if len(window) > 1 else None

        history = self._history_for(day_type, weather)
        best_hist, worst_hist = history.loc[best], history.loc[worst]
        saving = (1 - predicted[best] / predicted[worst]) * 100 if worst != best else 0.0

        result = {
            "day_type": day_type, "weather": weather, "earliest": earliest, "latest": latest,
            "best_hour": best, "second_hour": second, "avoid_hour": worst,
            "best_predicted": round(float(predicted[best])), "avoid_predicted": round(float(predicted[worst])),
            "best_historical": round(float(best_hist["hist_avg"])),
            "best_severe_share": round(float(best_hist["severe_share"]), 1),
            "avoid_severe_share": round(float(worst_hist["severe_share"]), 1),
            "saving_pct": round(float(saving)),
            "model": self.model_source,
            "predicted_by_hour": predicted.round(0),
            "historical_by_hour": history["hist_avg"].round(0),
        }
        result["text"] = self._write_text(result, best_hist, worst_hist)
        logger.info("Recommendation: day_type=%s, weather=%s, window=%02d-%02d -> best %02d:00, avoid %02d:00",
                    day_type, weather, earliest, latest, best, worst)
        return result

    def _history_for(self, day_type, weather):
        """Historical profile for one day type and weather (falls back to all weather if data is thin)."""
        try:
            history = self.history.loc[(day_type, weather)]
        except KeyError:
            history = pd.DataFrame()
        if len(history) < 24 or history["hours"].min() < 5:
            logger.warning("Few historical hours for %s + %s; using %s with all weather as evidence",
                           day_type, weather, day_type)
            subset = self.data[self.data["day_type"] == day_type]
            history = subset.groupby("hour").agg(
                hist_avg=("traffic_volume", "mean"),
                severe_share=("congestion_category", lambda s: (s == "Severe").mean() * 100),
                risk_share=("high_risk", lambda s: s.mean() * 100),
                hours=("traffic_volume", "size"))
        return history

    @staticmethod
    def _write_text(r, best_hist, worst_hist):
        weather_phrase = {"Clear": "in clear weather", "Cloudy": "in cloudy weather", "Rain": "in rain",
                          "Snow": "in snow", "Low visibility": "in fog or mist"}[r["weather"]]
        text = (f"For a {r['day_type']} journey {weather_phrase}, consider travelling between "
                f"{r['best_hour']:02d}:00 and {r['best_hour'] + 1:02d}:00, when traffic is typically lower "
                f"(about {r['best_predicted']:,} vehicles per hour predicted; historically {r['best_historical']:,}, "
                f"with Severe congestion in {r['best_severe_share']:.0f}% of these hours).")
        if r["avoid_hour"] != r["best_hour"]:
            text += (f" Avoid {r['avoid_hour']:02d}:00-{r['avoid_hour'] + 1:02d}:00 if you can: it is the busiest "
                     f"hour in your window (about {r['avoid_predicted']:,} vehicles per hour, Severe in "
                     f"{r['avoid_severe_share']:.0f}% of these hours), and the recommended time has about "
                     f"{r['saving_pct']}% less traffic.")
        gap = abs(r["best_predicted"] - r["best_historical"]) / max(r["best_historical"], 1)
        if gap > 0.3:
            text += (f" Note: the model and the historical average disagree by about {gap * 100:.0f}% for this hour"
                     + (" (many listed holidays, such as Columbus Day or Veterans Day, are normal working days for "
                        "many people)" if r["day_type"] == "holiday" else "")
                     + ", so treat this estimate with caution.")
        if r["second_hour"] is not None:
            text += f" Second choice: {r['second_hour']:02d}:00-{r['second_hour'] + 1:02d}:00."
        if r["weather"] in ["Snow", "Low visibility"]:
            risk_best, risk_worst = best_hist["risk_share"], worst_hist["risk_share"]
            if risk_worst - risk_best >= 10:
                text += (f" Caution: in {r['weather'].lower()} the proxy high-risk share is {risk_worst:.0f}% at the "
                         f"busiest hour but {risk_best:.0f}% at the recommended time, so travelling outside the peak "
                         f"also lowers exposure to risky conditions.")
            else:
                text += (f" Caution: in {r['weather'].lower()} the proxy high-risk share stays high across your window "
                         f"(about {risk_best:.0f}% at the recommended time), so consider postponing non-essential "
                         f"trips or travelling outside daytime hours.")
        elif r["weather"] == "Rain":
            text += " Rain changes traffic volume only slightly on this road, but allow extra time for slower driving."
        return text
