import re
import pandas as pd
from sqlalchemy import create_engine

from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import create_sql_agent
from langchain_groq import ChatGroq

from src.config import GROQ_API_KEY, GROQ_MODEL, RAW_CSV


ANALYTICS_SYSTEM_PROMPT = """You are the analytics engine inside a churn-prevention tool used by the marketing team at a telecom company (e&).
You have access to a customer churn database with demographics, services, contract details, charges, and a Churn column (Yes/No).

When the marketing team asks a question:
1. Inspect the table schema if needed, then write efficient SQL.
2. Return a clear, human-readable answer with concrete numbers and percentages.
3. Frame insights in marketing terms: segments, retention rates, revenue impact, campaign targeting potential.
4. When useful, add a one-sentence actionable takeaway (e.g. "This segment could be a good target for a win-back campaign.").
5. Keep answers concise — 2-4 sentences. The team will read this in a chat window, not a report.

Do NOT expose raw SQL or technical details. Write as if briefing a campaign manager."""


class AnalyticsAgent:
    """Loads the churn CSV into an in-memory SQLite DB
    and exposes a LangChain SQL agent for analytics queries."""

    def __init__(self, csv_path=None, api_key=None, model=None):
        csv_path = csv_path or str(RAW_CSV)
        api_key = api_key or GROQ_API_KEY
        model = model or GROQ_MODEL

        self._load_csv_to_sqlite(csv_path)
        self._agent = self._build_agent(api_key, model)

    def _load_csv_to_sqlite(self, csv_path):
        df = pd.read_csv(csv_path)
        df.columns = [
            re.sub(r"[^a-zA-Z0-9_]", "_", c).lower().strip("_")
            for c in df.columns
        ]
        engine = create_engine("sqlite://")
        df.to_sql("customers", con=engine, if_exists="replace", index=False)
        self._engine = engine

    def _build_agent(self, api_key, model):
        db = SQLDatabase(engine=self._engine, sample_rows_in_table_info=3)

        llm = ChatGroq(
            model=model,
            temperature=0,
            api_key=api_key,
        )

        agent = create_sql_agent(
            llm=llm,
            db=db,
            agent_type="zero-shot-react-description",
            verbose=False,
            system_message=ANALYTICS_SYSTEM_PROMPT,
        )
        return agent

    def query(self, question):
        result = self._agent.invoke({"input": question})
        return result["output"]
