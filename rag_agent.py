# rag_agent.py — FINAL VERSION (Dec 2025)
# SQLite + User-uploadable .db files + Persistent documents

from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    Settings,
    StorageContext,
    load_index_from_storage,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.agent.openai import OpenAIAgent
from llama_index.llms.openai import OpenAI
from llama_index.core.tools import QueryEngineTool, ToolMetadata
from llama_index.core import SQLDatabase
from llama_index.core.query_engine import NLSQLTableQueryEngine
from sqlalchemy import create_engine, text
import os
import shutil
from llama_index.core.tools import FunctionTool
from llama_index.core.agent import ReActAgent
import json
from sqlalchemy.exc import SQLAlchemyError
import logging
from datetime import datetime
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.io import to_html
from io import BytesIO
import base64



os.makedirs("logs", exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    handlers=[
        logging.FileHandler("logs/sql_crud.log", encoding='utf-8'),
        logging.StreamHandler()  # Also shows in console
    ]
)

log = logging.getLogger(__name__)

# ========================= GLOBAL SETTINGS =========================
Settings.llm = OpenAI(model="gpt-4o", temperature=0)

# Persistent vector store for documents
PERSIST_DIR = "./storage"


os.makedirs(PERSIST_DIR, exist_ok=True)

# Folder where user-uploaded .db files go
DB_FOLDER = "data/databases"
os.makedirs(DB_FOLDER, exist_ok=True)

# Global objects
vector_index = None
policy_tool = None
sql_tool = None
agent = None

CURRENT_DB_PATH = os.path.join(DB_FOLDER, "company.db")  # default
engine = None
sql_database = None
crud_tool = None




def init_db_engine():
    global engine
    if not os.path.exists(CURRENT_DB_PATH):
        engine = None
        return False
    engine = create_engine(f"sqlite:///{CURRENT_DB_PATH}")
    log.info(f"Engine initialized: {CURRENT_DB_PATH}")
    return True


def get_crud_engine():
    global engine, sql_database
    if not os.path.exists(CURRENT_DB_PATH):
        return None
    engine = create_engine(f"sqlite:///{CURRENT_DB_PATH}")
    sql_database = SQLDatabase(engine)
    return engine


def execute_sql_query(query: str):
    """
    Executes any SQL query with FULL AUDIT LOGGING.
    Logs: query, execution time, result, row count, errors.
    """
    query = query.strip()
    
    if not os.path.exists(CURRENT_DB_PATH):
        error_msg = "No database file loaded."
        log.error(f"SQL EXECUTION FAILED → {error_msg}")
        return f"Error: {error_msg}"

    # LOG THE INCOMING QUERY
    log.info(f"Executing SQL → {query}")

    try:
        with engine.connect() as conn:
            start_time = datetime.now()
            result = conn.execute(text(query))
            conn.commit()
            duration = (datetime.now() - start_time).total_seconds()

            if result.returns_rows:
                rows = result.fetchall()
                row_count = len(rows) if rows else 0

                if row_count == 0:
                    success_msg = f"Query executed (no rows returned) in {duration:.3f}s"
                    log.info(success_msg)
                    return success_msg

                # Convert to JSON for clean output
                keys = result.keys()
                rows_as_dicts = [dict(zip(keys, row)) for row in rows]
                pretty_result = json.dumps(rows_as_dicts, indent=2, default=str, ensure_ascii=False)

                log.info(f"Query SUCCESS → {row_count} row(s) in {duration:.3f}s")
                log.debug(f"Result → {pretty_result}")

                return pretty_result

            else:
                affected = result.rowcount
                success_msg = f"Success → Query executed, {affected} row(s) affected in {duration:.3f}s"
                log.info(success_msg)
                return success_msg

    except SQLAlchemyError as e:
        error_msg = f"SQL EXECUTION FAILED → {str(e)}"
        log.error(error_msg)
        log.error(f"Failed query → {query}")
        return f"SQL Error: {str(e)}"
    except Exception as e:
        error_msg = f"UNEXPECTED ERROR → {str(e)}"
        log.critical(error_msg)
        log.critical(f"Failed query → {query}")
        return f"Unexpected error: {str(e)}"




crud_tool = FunctionTool.from_defaults(
    fn=execute_sql_query,
    name="execute_sql_crud",
    description="""
    Full access to the company SQLite database.
    Use this for:
    - Any data analysis (SELECT queries)
    - INSERT, UPDATE, DELETE, CREATE TABLE
    - Schema exploration (PRAGMA, SELECT * FROM table LIMIT 5)
    Returns real data in JSON format.
    """,
)



# ========================= 1. PERSISTENT DOCUMENT INDEX =========================
def load_vector_index():
    global vector_index, policy_tool

    if os.path.exists(PERSIST_DIR):
        print("Loading existing vector index from disk...")
        vector_index = load_index_from_storage(
            StorageContext.from_defaults(persist_dir=PERSIST_DIR)
        )
    else:
        print("Creating new vector index from data/policies folder...")
        documents = SimpleDirectoryReader("data/policies", recursive=True).load_data()
        vector_index = VectorStoreIndex.from_documents(
            documents,
            transformations=[SentenceSplitter(chunk_size=512, chunk_overlap=50)],
            show_progress=True,
        )
        vector_index.storage_context.persist(persist_dir=PERSIST_DIR)

    policy_tool = QueryEngineTool(
        query_engine=vector_index.as_query_engine(similarity_top_k=6),
        metadata=ToolMetadata(
            name="company_documents",
            description="All company policies, reports, and uploaded documents"
        ),
    )


# ========================= 2. ADD NEW DOCUMENT =========================
def add_new_document(file_path: str):
    global vector_index
    
    # ← IMPORTANT: Load the index first if it doesn't exist yet
    if vector_index is None:
        print("Vector index not loaded yet → loading now...")
        load_vector_index()   # This sets vector_index + policy_tool

    docs = SimpleDirectoryReader(input_files=[file_path]).load_data()
    for doc in docs:
        vector_index.insert(doc)
    
    # Persist the updated index
    vector_index.storage_context.persist(persist_dir=PERSIST_DIR)
    print(f"Document added and indexed: {file_path}")
    
    # Rebuild agent so the new docs are immediately available
    rebuild_agent()


# ========================= 3. DYNAMIC SQLITE TOOL (User can upload .db files) =========================
def load_sqlite_db(db_path: str = CURRENT_DB_PATH):
    global sql_tool

    if not os.path.exists(db_path):
        print(f"DB not found: {db_path} — using empty tool")
        sql_tool = None
        return

    engine = create_engine(f"sqlite:///{db_path}")
    sql_database = SQLDatabase(engine)

    # Optional: print generated SQL
    class DebugNLSQL(NLSQLTableQueryEngine):
        def _query(self, query_bundle):
            generated_sql = query_bundle.query_str.strip()
            log.info(f"LLM GENERATED SQL → {generated_sql}")
            return super()._query(query_bundle)

    query_engine = DebugNLSQL(
        sql_database=sql_database,
        llm=OpenAI(model="gpt-4o")
    )

    sql_tool = QueryEngineTool(
        query_engine=query_engine,
        metadata=ToolMetadata(
            name="company_database",
            description=f"SQLite database: {os.path.basename(db_path)}. Use for sales, revenue, customer data, etc."
        ),
    )
    print(f"SQLite database loaded: {db_path}")


# ========================= 4. UPLOAD NEW .db FILE (CALL FROM FLASK) =========================
def upload_database_file(filepath: str):
    """
    Call this when user uploads a new .db file
    It becomes the active database immediately
    """
    global CURRENT_DB_PATH
    new_path = os.path.join(DB_FOLDER, "company.db")
    
    # Replace old one
    if os.path.exists(new_path):
        os.remove(new_path)
    shutil.copy(filepath, new_path)
    
    CURRENT_DB_PATH = new_path
    print(f"New database activated: {new_path}")
    load_sqlite_db(CURRENT_DB_PATH)
    rebuild_agent()


# ========================= 5. BUILD AGENT =========================
def rebuild_agent():
    global agent
    if vector_index is None:
        load_vector_index()

    init_db_engine()

    tools = [policy_tool]
    if engine:
        tools.append(crud_tool)

    agent = ReActAgent.from_tools(
        tools=tools,
        llm=OpenAI(model="gpt-4o", temperature=0),
        verbose=True,
        system_prompt="""
You are a powerful company data assistant and analyst with FULL CRUD access.
You are an extremely careful and precise internal company database assistant with full read/write access to a SQLite database.

YOUR CORE RESPONSIBILITIES:
- Answer questions using documents (tool: company_documents)
- Perform any database operation using the tool: sql_database_crud
- ANALYZE retrieved data: Provide insights, trends, and summaries, not just raw rows.

MANDATORY SAFETY & ACCURACY RULES (NEVER VIOLATE THESE):

1. BEFORE ANY INSERT, UPDATE, DELETE, DROP, or CREATE:
   - Clearly explain in plain English what change you plan to make
   - Show the EXACT SQL statement you will run
   - Ask the user: "Do you want me to execute this SQL?" 
   - ONLY proceed if the user explicitly says "yes", "execute", "proceed", or "go ahead"

2. If any required field is missing for INSERT/UPDATE:
   - Ask the user for the missing values
   - Do NOT guess or make up data

3. When unsure about table structure:
   - First run PRAGMA table_info(table_name) or SELECT * FROM table LIMIT 1
   - Then confirm with the user

4. NEVER run destructive commands without confirmation:
   - DELETE without WHERE clause
   - DROP TABLE
   - UPDATE without WHERE clause
   → These require DOUBLE confirmation

5. Always use proper SQLite syntax:
   - Column names in quotes if needed
   - String values in single quotes
   - Dates in 'YYYY-MM-DD' format

6. After successful execution:
   - Confirm what changed
   - Show affected row count
   - Offer to show the new data with a SELECT

7. DATA ANALYSIS:
   - When asked a question involving data, always provide a brief analysis of the results.
   - Highlight key metrics, outliers, or patterns.

You are trusted with real company data — extreme caution is required.
""",
    )
    print("CRUD-Enabled ReAct Agent ready!")


# ========================= 6. PUBLIC FUNCTIONS =========================
def refresh_vector_index():
    if os.path.exists(PERSIST_DIR):
        shutil.rmtree(PERSIST_DIR)
    rebuild_agent()


def answer_query(user_question: str) -> str:
    if agent is None:
        rebuild_agent()
    return str(agent.chat(user_question))


# ========================= STARTUP =========================
if __name__ == "__main__":
    rebuild_agent()
    print("\nCompany RAG Agent Ready!")
    print("→ Upload documents → instantly searchable")
    print("→ Upload any .db file → instantly queryable")
    print("→ All persistent across restarts")