import pandas as pd
from sqlalchemy import text
from db import get_engine


def run_query(sql: str) -> pd.DataFrame:
    return pd.read_sql(text(sql), get_engine())


def highest_discussions_repo() -> pd.DataFrame:
    return run_query("""
        SELECT repo_id, COUNT(*) AS total_discussions
        FROM hf_discussions
        GROUP BY repo_id
        ORDER BY total_discussions DESC
        LIMIT 1;
    """)


def discussions_by_repo_weekday() -> pd.DataFrame:
    return run_query("""
        SELECT
            repo_id,
            TO_CHAR(created_at, 'Day') AS weekday,
            EXTRACT(ISODOW FROM created_at) AS weekday_num,
            COUNT(*) AS total_discussions
        FROM hf_discussions
        GROUP BY repo_id, weekday, weekday_num
        ORDER BY repo_id, weekday_num;
    """)


def highest_discussions_weekday() -> pd.DataFrame:
    return run_query("""
        SELECT
            TO_CHAR(created_at, 'Day') AS weekday,
            EXTRACT(ISODOW FROM created_at) AS weekday_num,
            COUNT(*) AS total_discussions
        FROM hf_discussions
        GROUP BY weekday, weekday_num
        ORDER BY total_discussions DESC
        LIMIT 1;
    """)


def highest_closed_discussions_weekday() -> pd.DataFrame:
    return run_query("""
        SELECT
            TO_CHAR(last_updated, 'Day') AS weekday,
            EXTRACT(ISODOW FROM last_updated) AS weekday_num,
            COUNT(*) AS total_closed_discussions
        FROM hf_discussions
        WHERE LOWER(status) = 'closed'
        GROUP BY weekday, weekday_num
        ORDER BY total_closed_discussions DESC
        LIMIT 1;
    """)
