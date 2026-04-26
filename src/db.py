from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from config import DATABASE_URL


def get_engine() -> Engine:
    return create_engine(DATABASE_URL, pool_pre_ping=True)


def create_tables() -> None:
    engine = get_engine()
    ddl = """
    CREATE TABLE IF NOT EXISTS hf_repos (
        id SERIAL PRIMARY KEY,
        repo_id TEXT NOT NULL UNIQUE,
        repo_type TEXT NOT NULL,
        tag TEXT,
        likes INTEGER DEFAULT 0,
        downloads BIGINT DEFAULT 0,
        created_at TIMESTAMP NULL,
        last_modified TIMESTAMP NULL,
        pipeline_tag TEXT,
        author TEXT
    );

    CREATE TABLE IF NOT EXISTS hf_discussions (
        id SERIAL PRIMARY KEY,
        repo_id TEXT NOT NULL,
        discussion_num INTEGER,
        title TEXT,
        status TEXT,
        created_at TIMESTAMP NULL,
        last_updated TIMESTAMP NULL,
        is_pull_request BOOLEAN DEFAULT FALSE,
        UNIQUE(repo_id, discussion_num)
    );

    CREATE TABLE IF NOT EXISTS hf_repo_daily_metrics (
        id SERIAL PRIMARY KEY,
        repo_id TEXT NOT NULL,
        metric_date DATE NOT NULL,
        commits INTEGER DEFAULT 0,
        pull_requests INTEGER DEFAULT 0,
        UNIQUE(repo_id, metric_date)
    );
    """
    with engine.begin() as conn:
        conn.execute(text(ddl))


def test_connection() -> bool:
    engine = get_engine()
    with engine.connect() as conn:
        conn.execute(text("SELECT 1"))
    return True
