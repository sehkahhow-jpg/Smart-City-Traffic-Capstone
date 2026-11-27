"""
visualizations.py - Task 3: Matplotlib charts of traffic patterns.

Charts (saved to the figures folder):
    1. fig1_hourly_weekday_weekend.png  - average traffic by hour, weekday vs weekend
    2. fig2_congestion_by_hour.png      - share of each congestion category by hour
    3. fig3_traffic_by_weather.png      - average traffic by weather condition
    4. fig4_monthly_trend.png           - monthly average traffic over time
"""

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")           # save images without opening a window
import matplotlib.pyplot as plt
import pandas as pd

logger = logging.getLogger(__name__)

BLUE = "#257de0"
ORANGE = "#f47230"
GREY_TEXT = "#5c5c5c"
CATEGORY_ORDER = ["Low", "Medium", "High", "Severe"]
CATEGORY_COLOURS = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]   # light to dark blue


def style_axes(ax):
    """Simple, clean axes: no top/right border, light grid behind the data."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)


def save_figure(fig, file_path):
    """Save a figure, log the path, and close it."""
    file_path = Path(file_path)
    try:
        fig.savefig(file_path, dpi=150, bbox_inches="tight")
    except OSError:
        logger.error("Could not save figure to %s", file_path, exc_info=True)
        raise
    finally:
        plt.close(fig)
    logger.info("Saved figure: %s", file_path)


def plot_hourly_weekday_weekend(df, fig_dir):
    """Chart 1: average traffic by hour, one line for weekdays and one for weekends."""
    hourly = df.groupby(["is_weekend", "hour"])["traffic_volume"].mean().unstack(level=0)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(hourly.index, hourly[0], color=BLUE, linewidth=2, marker="o", markersize=4, label="Weekday")
    ax.plot(hourly.index, hourly[1], color=ORANGE, linewidth=2, marker="o", markersize=4, label="Weekend")

    peak_hour = hourly[0].idxmax()
    ax.annotate(f"Weekday peak {peak_hour:02d}:00\n({hourly[0].max():,.0f} vehicles)",
                xy=(peak_hour, hourly[0].max()), xytext=(peak_hour - 6.5, hourly[0].max() - 300),
                fontsize=9, color=GREY_TEXT, arrowprops=dict(arrowstyle="-", color=GREY_TEXT))

    ax.set_title("Average traffic by hour: weekday vs weekend")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Average vehicles per hour")
    ax.set_xticks(range(0, 24, 2))
    ax.legend(frameon=False)
    style_axes(ax)
    save_figure(fig, Path(fig_dir) / "fig1_hourly_weekday_weekend.png")


def plot_congestion_by_hour(df, fig_dir):
    """Chart 2: percentage of hours in each congestion category, for each hour of the day."""
    share = pd.crosstab(df["hour"], df["congestion_category"], normalize="index") * 100
    share = share[CATEGORY_ORDER]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    bottom = pd.Series(0.0, index=share.index)
    for category, colour in zip(CATEGORY_ORDER, CATEGORY_COLOURS):
        ax.bar(share.index, share[category], bottom=bottom, color=colour,
               edgecolor="white", linewidth=1, width=0.85, label=category)
        bottom += share[category]

    ax.set_title("Share of congestion categories by hour of day")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Share of hours (%)")
    ax.set_xticks(range(0, 24, 2))
    ax.set_ylim(0, 100)
    ax.legend(title="Congestion", frameon=False, bbox_to_anchor=(1.01, 1), loc="upper left")
    style_axes(ax)
    save_figure(fig, Path(fig_dir) / "fig2_congestion_by_hour.png")


def plot_traffic_by_weather(df, fig_dir, min_hours=100):
    """Chart 3: average traffic for each weather type with at least min_hours of data."""
    stats = df.groupby("weather_main")["traffic_volume"].agg(["mean", "count"])
    left_out = stats[stats["count"] < min_hours]
    if len(left_out) > 0:
        logger.info("Weather chart: %d weather types with fewer than %d hours not shown: %s",
                    len(left_out), min_hours, list(left_out.index))
    stats = stats[stats["count"] >= min_hours].sort_values("mean")

    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.barh(stats.index, stats["mean"], color=BLUE, height=0.65)
    for bar, count in zip(bars, stats["count"]):
        ax.text(bar.get_width() + 30, bar.get_y() + bar.get_height() / 2,
                f"{bar.get_width():,.0f}  (n={count:,})", va="center", fontsize=8.5, color=GREY_TEXT,
                bbox=dict(facecolor="white", edgecolor="none", pad=1))

    overall = df["traffic_volume"].mean()
    ax.axvline(overall, color=GREY_TEXT, linestyle="--", linewidth=1)
    ax.text(overall, len(stats) - 0.35, f" overall average {overall:,.0f}", fontsize=8.5, color=GREY_TEXT)

    ax.set_title(f"Average traffic by weather condition (types with at least {min_hours} hours)")
    ax.set_xlabel("Average vehicles per hour")
    ax.set_xlim(0, stats["mean"].max() * 1.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    save_figure(fig, Path(fig_dir) / "fig3_traffic_by_weather.png")


def plot_monthly_trend(df, fig_dir):
    """Chart 4: monthly average traffic over time, with missing months left as gaps."""
    monthly = df.set_index("date_time")["traffic_volume"].resample("MS").mean()
    hours = df.set_index("date_time")["traffic_volume"].resample("MS").count()
    monthly[hours < 200] = float("nan")          # months with very little data are not plotted

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(monthly.index, monthly.values, color=BLUE, linewidth=2, marker="o", markersize=3.5)

    # shade the long period with no data
    gap_months = monthly[monthly.isna()].index
    if len(gap_months) > 0:
        logger.info("Monthly trend: %d months have no or very little data and are shown as gaps", len(gap_months))
    ax.axvspan(pd.Timestamp("2014-08-15"), pd.Timestamp("2015-06-15"), color="#efefef")
    ax.text(pd.Timestamp("2014-09-01"), monthly.min() + 50, "No data\n(Aug 2014 - Jun 2015)",
            fontsize=9, color=GREY_TEXT)

    ax.set_title("Monthly average traffic, Oct 2012 to Sep 2018")
    ax.set_xlabel("Month")
    ax.set_ylabel("Average vehicles per hour")
    style_axes(ax)
    save_figure(fig, Path(fig_dir) / "fig4_monthly_trend.png")


def run_visualizations(df, fig_dir):
    """Create all charts."""
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df["date_time"]):
        df["date_time"] = pd.to_datetime(df["date_time"])

    logger.info("Creating visualisations in %s", fig_dir)
    plot_hourly_weekday_weekend(df, fig_dir)
    plot_congestion_by_hour(df, fig_dir)
    plot_traffic_by_weather(df, fig_dir)
    plot_monthly_trend(df, fig_dir)
    logger.info("All 4 figures created")
