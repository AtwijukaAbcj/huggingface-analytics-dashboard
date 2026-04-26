import warnings
import pandas as pd
import plotly.express as px
from prophet import Prophet
from sqlalchemy import text
from statsmodels.tsa.arima.model import ARIMA
from db import get_engine

warnings.filterwarnings("ignore")


def _sql(query: str) -> pd.DataFrame:
    return pd.read_sql(text(query), get_engine())


def prophet_forecast_discussions(status_filter: str | None = None, periods: int = 14):
    """Forecast created (or closed) discussions per model using Facebook Prophet."""
    where = ""
    if status_filter:
        where = f"AND LOWER(status) = '{status_filter.lower()}'"
    df = _sql(f"""
        SELECT repo_id, DATE(created_at) AS ds, COUNT(*) AS y
        FROM hf_discussions
        WHERE created_at IS NOT NULL {where}
        GROUP BY repo_id, DATE(created_at)
        ORDER BY repo_id, ds;
    """)
    if df.empty:
        raise ValueError("Not enough discussion data for Prophet forecast.")

    all_forecasts = []
    for repo_id, group in df.groupby("repo_id"):
        group_df = group[["ds", "y"]].copy()
        group_df["ds"] = pd.to_datetime(group_df["ds"])
        if len(group_df) < 2:
            continue
        model = Prophet(daily_seasonality=True)
        model.fit(group_df)
        future = model.make_future_dataframe(periods=periods)
        forecast = model.predict(future)
        forecast["repo_id"] = repo_id
        all_forecasts.append(forecast[["ds", "yhat", "yhat_lower", "yhat_upper", "repo_id"]])

    if not all_forecasts:
        raise ValueError("Could not produce a forecast for any model.")

    combined = pd.concat(all_forecasts, ignore_index=True)
    title = (
        "Prophet Forecast: Closed Discussions per Model"
        if status_filter == "closed"
        else "Prophet Forecast: Created Discussions per Model"
    )
    fig = px.line(combined, x="ds", y="yhat", color="repo_id", title=title)
    return combined, fig


def arima_forecast(metric: str = "pull_requests", periods: int = 14):
    """Forecast pull_requests or commits per model using StatsModels ARIMA."""
    if metric not in {"pull_requests", "commits"}:
        raise ValueError("metric must be either 'pull_requests' or 'commits'")
    df = _sql(f"""
        SELECT repo_id, metric_date AS day, {metric} AS y
        FROM hf_repo_daily_metrics
        ORDER BY repo_id, metric_date;
    """)
    if df.empty:
        raise ValueError("Not enough metric data for StatsModels forecast.")

    all_forecasts = []
    for repo_id, group in df.groupby("repo_id"):
        group_df = group.sort_values("day")
        series = group_df["y"].astype(float)
        if len(series) < 10:
            continue
        try:
            model = ARIMA(series, order=(1, 1, 1)).fit()
            pred = model.forecast(steps=periods)
            future_dates = pd.date_range(
                pd.to_datetime(group_df["day"].max()) + pd.Timedelta(days=1),
                periods=periods,
            )
            forecast = pd.DataFrame({"day": future_dates, "forecast": pred.values, "repo_id": repo_id})
            all_forecasts.append(forecast)
        except Exception:
            continue

    if not all_forecasts:
        raise ValueError("Not enough metric data for StatsModels forecast.")

    combined = pd.concat(all_forecasts, ignore_index=True)
    fig = px.line(combined, x="day", y="forecast", color="repo_id", title=f"StatsModels Forecast: {metric} per Model")
    return combined, fig
