import streamlit as st
import pandas as pd
import plotly.io as pio

from db import create_tables, test_connection
from data_ingestion import run_ingestion
from queries import (
    highest_discussions_repo,
    discussions_by_repo_weekday,
    highest_discussions_weekday,
    highest_closed_discussions_weekday,
)
from charts import (
    line_discussions_over_time,
    pie_discussions_by_model,
    bar_likes_by_model,
    bar_downloads_by_model,
    closed_issues_per_week,
    stacked_open_closed_by_model,
)
from forecasting import prophet_forecast_discussions, arima_forecast
from agent import run_agent_query, run_agent_chart

st.set_page_config(page_title="HF AI Data Analyst", layout="wide")

# ── Session state defaults ─────────────────────────────────────────────────────
for _k, _v in {
    "chat_history": [],
    "current_chart_json": None,
    "custom_chart_json": None,
    "custom_chart_code": None,
    "page": "Text & Table Queries",
}.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

# ── Sidebar: nav + setup ───────────────────────────────────────────────────────
with st.sidebar:
    st.title("HF Data Analyst")
    st.divider()

    st.markdown("### Navigation")
    pages = [
        "Text & Table Queries",
        "Charts",
        "Forecasting",
        "AI Agent",
    ]
    for p in pages:
        if st.button(p, use_container_width=True, key=f"nav_{p}"):
            st.session_state.page = p

    st.divider()
    with st.expander("Setup"):
        if st.button("Create DB Tables", use_container_width=True):
            create_tables()
            st.success("Tables created.")
        if st.button("Test DB Connection", use_container_width=True):
            test_connection()
            st.success("Connection OK.")
        st.divider()
        limit = st.number_input("Top models per tag", min_value=1, max_value=10, value=5)
        if st.button("Run HF Ingestion", use_container_width=True):
            with st.spinner("Fetching..."):
                repos, discussions, metrics = run_ingestion(limit_per_tag=int(limit))
            st.success(f"{len(repos)} repos, {len(discussions)} discussions, {len(metrics)} metric rows")


st.title(st.session_state.page)
st.divider()

if st.session_state.page == "Text & Table Queries":
    st.caption("Click any button to run the query against Postgres.")

    c1, c2 = st.columns(2)
    c3, c4 = st.columns(2)

    with c1:
        st.markdown("**1. Repo with highest discussions**")
        if st.button("Run Query 1", use_container_width=True):
            st.dataframe(highest_discussions_repo(), use_container_width=True)

    with c2:
        st.markdown("**2. Discussions by repo & weekday**")
        if st.button("Run Query 2", use_container_width=True):
            st.dataframe(discussions_by_repo_weekday(), use_container_width=True)

    with c3:
        st.markdown("**3. Weekday with most discussions**")
        if st.button("Run Query 3", use_container_width=True):
            st.dataframe(highest_discussions_weekday(), use_container_width=True)

    with c4:
        st.markdown("**4. Weekday with most closed discussions**")
        if st.button("Run Query 4", use_container_width=True):
            st.dataframe(highest_closed_discussions_weekday(), use_container_width=True)

elif st.session_state.page == "Charts":

    st.subheader("Required Charts")
    col_sel, col_btn = st.columns([4, 1])
    with col_sel:
        chart_choice = st.selectbox(
            "Chart type",
            [
                "Line: Discussions Over Time",
                "Pie: Discussion Distribution",
                "Bar: Likes by Model",
                "Bar: Downloads by Model",
                "Bar: Closed Discussions per Week",
                "Stacked Bar: Open vs Closed Discussions",
            ],
        )
    with col_btn:
        st.write("")
        st.write("")
        gen_btn = st.button("Generate", use_container_width=True, key="gen_preset")

    if gen_btn:
        with st.spinner("Building chart..."):
            if chart_choice.startswith("Line"):
                _fig = line_discussions_over_time()
            elif chart_choice.startswith("Pie"):
                _fig = pie_discussions_by_model()
            elif "Likes" in chart_choice:
                _fig = bar_likes_by_model()
            elif "Downloads" in chart_choice:
                _fig = bar_downloads_by_model()
            elif "Closed" in chart_choice:
                _fig = closed_issues_per_week()
            else:
                _fig = stacked_open_closed_by_model()
            st.session_state.current_chart_json = pio.to_json(_fig)

    if st.session_state.current_chart_json:
        _fig = pio.from_json(st.session_state.current_chart_json)
        st.plotly_chart(_fig, use_container_width=True)
        st.download_button(
            "Save Chart as HTML",
            pio.to_html(_fig, full_html=True).encode("utf-8"),
            file_name="chart.html",
            mime="text/html",
        )

    st.divider()
    st.subheader("Create Custom Chart")
    st.caption("Describe any chart — the AI will generate it from your data.")

    custom_desc = st.text_area(
        "desc",
        placeholder='e.g. "Bar chart of top 10 repos by downloads"',
        label_visibility="collapsed",
        key="custom_chart_input",
    )
    if st.button("Generate Custom Chart", key="gen_custom") and custom_desc.strip():
        with st.spinner("AI is building your chart..."):
            try:
                _code, _fig, _result = run_agent_chart(custom_desc.strip())
                st.session_state.custom_chart_code = _code
                st.session_state.custom_chart_json = pio.to_json(_fig) if _fig else None
                if not _fig:
                    st.warning(f"No chart returned. Result: {_result}")
            except Exception as e:
                st.error(str(e))

    if st.session_state.custom_chart_json:
        _fig = pio.from_json(st.session_state.custom_chart_json)
        st.plotly_chart(_fig, use_container_width=True)
        st.download_button(
            "Save Custom Chart as HTML",
            pio.to_html(_fig, full_html=True).encode("utf-8"),
            file_name="custom_chart.html",
            mime="text/html",
            key="dl_custom",
        )

    if st.session_state.custom_chart_code:
        with st.expander("View generated code"):
            st.code(st.session_state.custom_chart_code, language="python")

elif st.session_state.page == "Forecasting":
    st.caption("Prophet (Facebook) and StatsModels ARIMA — one trend line per model.")

    col_l, col_r = st.columns([4, 1])
    with col_l:
        forecast_choice = st.selectbox(
            "Forecast type",
            [
                "Prophet: Created Discussions per Model",
                "Prophet: Closed Discussions per Model",
                "StatsModels: Pull Requests per Model",
                "StatsModels: Commits per Model",
            ],
        )
    with col_r:
        st.write("")
        st.write("")
        run_fc = st.button("Run", use_container_width=True)

    if run_fc:
        with st.spinner("Running forecast..."):
            try:
                if forecast_choice == "Prophet: Created Discussions per Model":
                    df, fig = prophet_forecast_discussions(None)
                elif forecast_choice == "Prophet: Closed Discussions per Model":
                    df, fig = prophet_forecast_discussions("closed")
                elif "Pull Requests" in forecast_choice:
                    df, fig = arima_forecast("pull_requests")
                else:
                    df, fig = arima_forecast("commits")
                st.plotly_chart(fig, use_container_width=True)
                with st.expander("View forecast data table"):
                    st.dataframe(df.tail(20), use_container_width=True)
            except Exception as e:
                st.error(str(e))

elif st.session_state.page == "AI Agent":
    st.caption("Ask any question in plain English. gpt-4o-mini generates Python code; PythonREPLTool executes it against your data.")

    # Chat history display
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                if msg["role"] == "user":
                    st.markdown(msg["content"])
                else:
                    if msg.get("code"):
                        with st.expander("Generated code"):
                            st.code(msg["code"], language="python")
                    st.write(msg["output"] or "")

    query = st.chat_input("Ask a question about your Hugging Face data...")
    if query:
        st.session_state.chat_history.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    code, output = run_agent_query(query)
                    if code:
                        with st.expander("Generated code"):
                            st.code(code, language="python")
                    st.write(output or "")
                    st.session_state.chat_history.append(
                        {"role": "assistant", "code": code, "output": output or ""}
                    )
                except Exception as e:
                    st.error(str(e))

    if st.session_state.chat_history:
        if st.button("Clear Chat"):
            st.session_state.chat_history = []
            st.rerun()

