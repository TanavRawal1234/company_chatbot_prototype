# rag_agent.py — 100% WORKING FINAL VERSION (Dec 2025)

from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.agent.openai import OpenAIAgent          # ← CORRECT IMPORT
from llama_index.llms.openai import OpenAI
from llama_index.core.tools import QueryEngineTool, ToolMetadata
from llama_index.core import SQLDatabase
from llama_index.core.query_engine import NLSQLTableQueryEngine
from sqlalchemy import create_engine
from dotenv import load_dotenv
import os

load_dotenv()

# Global LLM
Settings.llm = OpenAI(model="gpt-4o", temperature=0)

# 1. Load company policies (text files in data/policies/)
documents = SimpleDirectoryReader("data/policies").load_data()
vector_index = VectorStoreIndex.from_documents(documents)

policy_tool = QueryEngineTool(
    query_engine=vector_index.as_query_engine(similarity_top_k=5),
    metadata=ToolMetadata(
        name="company_policies",
        description="Useful for questions about company rules, policies, returns, remote work, etc."
    ),
)

# 2. SQLite database (zero config)
engine = create_engine("sqlite:///data/company.db")
sql_database = SQLDatabase(engine, include_tables=["employees", "inventory"])

sql_query_engine = NLSQLTableQueryEngine(
    sql_database=sql_database,
    tables=["employees", "inventory"],
    llm=OpenAI(model="gpt-4o")
)

db_tool = QueryEngineTool(
    query_engine=sql_query_engine,
    metadata=ToolMetadata(
        name="company_database",
        description="Contains employee and inventory data. Use for questions about staff, salary, stock."
    ),
)

# 3. Create the agent
agent = OpenAIAgent.from_tools(
    tools=[policy_tool, db_tool],
    llm=OpenAI(model="gpt-4o"),
    verbose=True,
    system_prompt="""
You are a helpful internal company assistant.
Answer ONLY questions about company policies or internal data (employees/inventory).
If the question is off-topic, politely refuse.
"""
)

def answer_query(user_question: str) -> str:
    response = agent.chat(user_question)
    return str(response)