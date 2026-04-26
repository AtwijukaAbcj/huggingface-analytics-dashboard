import pandas as pd
import plotly.express as px
from sqlalchemy import text
from db import get_engine


def read_sql(query: str) -> pd.DataFrame:
    return pd.read_sql(text(query), get_engine())


def line_discussions_over_time():
    df = read_sql("""
        SELECT DATE(created_at) AS day, COUNT(*) AS discussions
        FROM hf_discussions
        GROUP BY DATE(created_at)
        ORDER BY day;
    """)
    return px.line(df, x="day", y="discussions", title="Total Discussions Over Time")


def pie_discussions_by_model():
    df = read_sql("""
        SELECT repo_id, COUNT(*) AS discussions
        FROM hf_discussions
        GROUP BY repo_id
        ORDER BY discussions DESC;
    """)
    return px.pie(df, names="repo_id", values="discussions", title="Discussion Share by Model")


def bar_likes_by_model():
    df = read_sql("SELECT repo_id, likes FROM hf_repos ORDER BY likes DESC;")
    return px.bar(df, x="repo_id", y="likes", title="Likes by Model")


def bar_downloads_by_model():
    df = read_sql("SELECT repo_id, downloads FROM hf_repos ORDER BY downloads DESC;")
    return px.bar(df, x="repo_id", y="downloads", title="Downloads by Model")


def closed_issues_per_week():
    df = read_sql("""
        SELECT DATE_TRUNC('week', last_updated)::date AS week, COUNT(*) AS closed_discussions
        FROM hf_discussions
        WHERE LOWER(status) = 'closed'
        GROUP BY DATE_TRUNC('week', last_updated)::date
        ORDER BY week;
    """)
    return px.bar(df, x="week", y="closed_discussions", title="Closed Discussions per Week")


def stacked_open_closed_by_model():
    df = read_sql("""
        SELECT repo_id, status, COUNT(*) AS count
        FROM hf_discussions
        GROUP BY repo_id, status
        ORDER BY repo_id;
    """)
    return px.bar(df, x="repo_id", y="count", color="status", title="Open and Closed Discussions by Model")
