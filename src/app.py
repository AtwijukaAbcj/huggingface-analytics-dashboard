import streamlit as st
import pandas as pd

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
from agent import run_agent_query

st.set_page_config(page_title="Hugging Face AI Data Analyst", layout="wide")
st.title("Bonus Assignment #1: Hugging Face AI Data Analyst")
st.write("Ask natural language questions about Hugging Face repositories, discussions, likes, downloads, commits, and pull requests.")

with st.sidebar:
    st.header("Setup")
    st.caption("Initialize or test your database and ingest data from Hugging Face.")
    if st.button("Create DB Tables", help="Create all required tables in the Postgres database."):
        create_tables()
        st.success("Tables created.")
    if st.button("Test DB Connection", help="Check if the database connection works."):
        test_connection()
        st.success("Database connection works.")
    limit = st.number_input("Top models per tag", min_value=1, max_value=10, value=5, help="Number of top models to fetch per tag.")
    if st.button("Run Hugging Face Ingestion", help="Fetch top models and discussions from Hugging Face and store in the database."):
        with st.spinner("Collecting data from Hugging Face and loading Postgres..."):
            repos, discussions, metrics = run_ingestion(limit_per_tag=int(limit))
        st.success(f"Loaded {len(repos)} repos, {len(discussions)} discussions, {len(metrics)} daily metric rows.")


st.header("Required Text/Table Queries")
st.caption("Run the required assignment queries and view results in table format.")
with st.expander("Show/Hide Text & Table Queries", expanded=True):
    col1, col2 = st.columns(2)
    with col1:
        if st.button("1. Repo with highest discussions", help="Show the repo with the most community discussions."):
            st.dataframe(highest_discussions_repo(), use_container_width=True)
        if st.button("2. Discussions by repo and weekday", help="Show a table of discussions for each repo by weekday."):
            st.dataframe(discussions_by_repo_weekday(), use_container_width=True)
    with col2:
        if st.button("3. Weekday with most discussions", help="Show which weekday has the most discussions across all repos."):
            st.dataframe(highest_discussions_weekday(), use_container_width=True)
        if st.button("4. Weekday with most closed discussions", help="Show which weekday has the most closed discussions."):
            st.dataframe(highest_closed_discussions_weekday(), use_container_width=True)


st.header("Required Charts")
st.caption("Visualize the data with assignment-required charts. Select a chart and click Generate.")
with st.expander("Show/Hide Charts", expanded=True):
    chart_choice = st.selectbox(
        "Choose a chart",
        [
            "Line: Discussions Over Time",
            "Pie: Discussion Distribution",
            "Bar: Likes by Model",
            "Bar: Downloads by Model",
            "Bar: Closed Discussions per Week",
            "Stacked Bar: Open vs Closed Discussions",
        ],
        help="Select a chart type to visualize the data."
    )
    if st.button("Generate Chart", help="Generate the selected chart."):
        if chart_choice.startswith("Line"):
            st.plotly_chart(line_discussions_over_time(), use_container_width=True)
        elif chart_choice.startswith("Pie"):
            st.plotly_chart(pie_discussions_by_model(), use_container_width=True)
        elif chart_choice.startswith("Bar: Likes"):
            st.plotly_chart(bar_likes_by_model(), use_container_width=True)
        elif chart_choice.startswith("Bar: Downloads"):
            st.plotly_chart(bar_downloads_by_model(), use_container_width=True)
        elif chart_choice.startswith("Bar: Closed"):
            st.plotly_chart(closed_issues_per_week(), use_container_width=True)
        else:
            st.plotly_chart(stacked_open_closed_by_model(), use_container_width=True)


st.header("Forecasting")
st.caption("Forecast future trends using Prophet and StatsModels. Select a forecast type and run.")
with st.expander("Show/Hide Forecasting", expanded=True):
    forecast_choice = st.selectbox("Choose forecast", ["Prophet: Created Discussions per Model", "Prophet: Closed Discussions per Model", "StatsModels: Pull Requests per Model", "StatsModels: Commits per Model"], help="Select a forecasting method and metric.")
    if st.button("Run Forecast", help="Run the selected forecast and view results."):
        try:
            if forecast_choice == "Prophet: Created Discussions per Model":
                df, fig = prophet_forecast_discussions(None)
            elif forecast_choice == "Prophet: Closed Discussions per Model":
                df, fig = prophet_forecast_discussions("closed")
            elif forecast_choice == "StatsModels: Pull Requests per Model":
                df, fig = arima_forecast("pull_requests")
            else:
                df, fig = arima_forecast("commits")
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(df.tail(20), use_container_width=True)
        except Exception as e:
            st.error(str(e))


st.header("Natural Language Agent")
st.caption("Ask any question in natural language. The agent will generate and execute Python code to answer using your data.")
with st.expander("Show/Hide Agent", expanded=True):
    query = st.text_area("Enter your query exactly as natural language", placeholder="Which Hugging Face model repo has the highest number of Community Discussions created?", help="Type your question in plain English. Example: 'Which repo has the most discussions?'")
    if st.button("Ask Agent", help="Submit your question to the agent."):
        try:
            code, output = run_agent_query(query)
            st.subheader("Generated Python Code")
            st.code(code, language="python")
            st.subheader("Output")
            st.write(output)
        except Exception as e:
            st.error(str(e))
