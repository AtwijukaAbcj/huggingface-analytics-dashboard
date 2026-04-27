from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from langchain_openai import ChatOpenAI
from langchain_experimental.tools.python.tool import PythonREPLTool
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from sqlalchemy import text

from config import OPENAI_API_KEY, DATABASE_URL
from db import get_engine

SCHEMA_DESCRIPTION = """
Database tables:
1. hf_repos(repo_id, repo_type, tag, likes, downloads, created_at, last_modified, pipeline_tag, author)
2. hf_discussions(repo_id, discussion_num, title, status, created_at, last_updated, is_pull_request)
3. hf_repo_daily_metrics(repo_id, metric_date, commits, pull_requests)

Use PostgreSQL SQL. Return only executable Python code. The code should create a variable named result.
If a chart is requested, create a Plotly figure named fig and set result to a short explanation.
Use pandas, sqlalchemy text, and plotly.express as px if needed.
Assume `engine` already exists.
"""


def llm_to_python(user_query: str) -> str:
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY is missing. Add it to your .env file.")
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SCHEMA_DESCRIPTION),
            ("human", "User query: {query}"),
        ]
    )
    chain = prompt | llm | StrOutputParser()
    code = chain.invoke({"query": user_query})
    return code.replace("```python", "").replace("```", "").strip()


def run_agent_query(user_query: str):
    code = llm_to_python(user_query)
    repl = PythonREPLTool()
    prelude = f"""
import pandas as pd
import plotly.express as px
from sqlalchemy import create_engine, text
engine = create_engine({DATABASE_URL!r})
"""
    full_code = prelude + "\n" + code + "\nprint(result)"
    output = repl.run(full_code)
    return code, output


def run_agent_chart(description: str):
    """Generate and return a Plotly figure from a natural language chart description.
    Executes LLM-generated code locally (demo/local use only).
    """
    engine = get_engine()
    code = llm_to_python(
        description + " Create a Plotly figure named `fig`. Set result to a one-line description."
    )
    local_ns: dict = {
        "engine": engine,
        "pd": pd,
        "px": px,
        "go": go,
        "text": text,
    }
    exec(compile(code, "<string>", "exec"), local_ns)  # nosec — local demo app only
    fig = local_ns.get("fig")
    result = local_ns.get("result", "Chart generated.")
    return code, fig, result


def run_sql_direct(sql: str) -> pd.DataFrame:
    return pd.read_sql(text(sql), get_engine())
