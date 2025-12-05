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
from sqlalchemy import create_engine
import os
import shutil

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
            print("\nSQL Query →", query_bundle.query_str.strip())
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
    global agent, policy_tool, sql_tool


    if vector_index is None:
        load_vector_index()
        
    load_sqlite_db(CURRENT_DB_PATH)  # loads current .db

    tools = [policy_tool]
    if sql_tool:
        tools.append(sql_tool)

    agent = OpenAIAgent.from_tools(
        tools=tools,
        llm=OpenAI(model="gpt-4o"),
        verbose=True,
        system_prompt="""
You are a helpful company assistant.
- Use 'company_documents' for policies, reports, and uploaded files.
- Use 'company_database' only for numbers, sales, revenue, or data questions.
- Always be accurate and cite your source.
- Be professional and concise.
        """,
    )
    print("Agent rebuilt successfully")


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