# Bonus Assignment #1: Hugging Face AI Data Analyst

This project uses Python 3.11, Hugging Face API, Postgres, Streamlit, LangChain/LangGraph-compatible tools, gpt-4o-mini, PythonREPLTool, Prophet, and StatsModels.

## Folder Structure

```text
src/        Source code

doc/        Documentation and demo video link
requirements.txt
.env.example
```

## 1. Create Environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate   # Mac/Linux
# .venv\Scripts\activate    # Windows
pip install -r requirements.txt
```

## 2. Configure Environment Variables

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

Edit `.env` and add:

```text
OPENAI_API_KEY=your_key
HF_TOKEN=your_huggingface_token_optional
DATABASE_URL=postgresql+psycopg2://postgres:postgres@localhost:5432/hf_bonus_assignment
```

## 3. Create Postgres Database

```sql
CREATE DATABASE hf_bonus_assignment;
```

## 4. Run Data Ingestion

```bash
cd src
python data_ingestion.py
```

This retrieves the top Hugging Face models by tag, stores repository metadata, retrieves discussions where available, and generates daily metrics for commits and pull requests.

## 5. Run Streamlit App

```bash
cd src
streamlit run app.py
```

## Required Natural Language Queries

Enter these in the Streamlit app:

1. Which Hugging Face model/dataset repo has the highest number of Community Discussions created?
2. Create a table of the total number of Discussions created for every repo for every day of the week.
3. Which day of the week has the highest number of total Discussions created across all tracked Hugging Face repos?
4. Which day of the week has the highest number of total Discussions marked as Closed for all Hugging Face repos?

## Required Charts

The Streamlit app includes:

1. Line chart of total discussions over time
2. Pie chart of discussions by model
3. Bar chart of likes by model
4. Bar chart of downloads by model
5. Bar chart of closed discussions by week
6. Stacked bar chart of open and closed discussions by model
7. Prophet forecast for created discussions
8. Prophet forecast for closed discussions
9. StatsModels forecast for pull requests
10. StatsModels forecast for commits

## Demo Video

Add the Panopto demo link in `doc/demo_video_link.txt`.
