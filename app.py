# app.py — Fixed for Multi-Agent System

from flask import Flask, request, jsonify, render_template
from multiple_agent import *  # Import everything from the optimized multi-agent system
import os

app = Flask(__name__)

UPLOAD_DOCS_FOLDER = "data/policies"
UPLOAD_DB_FOLDER = "data/databases"
os.makedirs(UPLOAD_DOCS_FOLDER, exist_ok=True)
os.makedirs(UPLOAD_DB_FOLDER, exist_ok=True)


@app.route("/")
def index():
    return render_template("index.html")


# ====================== UPLOAD DOCUMENT ======================
@app.route("/upload_document", methods=["POST"])
def upload_document():
    if "file" not in request.files:
        return jsonify({"error": "No file"}), 400
    
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    allowed_exts = (".txt", ".pdf", ".docx", ".csv")
    if not file.filename.lower().endswith(allowed_exts):
        return jsonify({"error": "Only .txt, .pdf, .docx, .csv files allowed"}), 400

    save_path = os.path.join(UPLOAD_DOCS_FOLDER, file.filename)
    file.save(save_path)
    
    try:
        add_new_document(save_path)
        return jsonify({
            "success": True,
            "message": f"Document '{file.filename}' added and searchable!"
        })
    except Exception as e:
        print(f"Error uploading document: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/upload_database", methods=["POST"])
def upload_database():
    if "file" not in request.files:
        return jsonify({"error": "No file"}), 400
    
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    if not file.filename.lower().endswith((".db", ".sqlite", ".sqlite3")):
        return jsonify({"error": "Only .db, .sqlite, .sqlite3 files allowed"}), 400

    temp_path = os.path.join(UPLOAD_DB_FOLDER, file.filename)
    file.save(temp_path)
    
    try:
        upload_database_file(temp_path)
        return jsonify({
            "success": True,
            "message": f"Database '{file.filename}' is now active!",
            "filename": "company.db"
        })
    except Exception as e:
        print(f"Error uploading database: {e}")
        return jsonify({"error": str(e)}), 500


# ====================== CHAT ======================
@app.route("/chat", methods=["POST"])
def chat():
    user_message = request.json.get("message", "").strip()
    if not user_message:
        return jsonify({"reply": "Please type a question."})

    try:
        # Call the multi-agent answer_query function
        reply = answer_query(user_message)
        
        # Check for visualization
        has_plotly_script = 'plotly' in reply.lower() and '<script' in reply
        has_plotly_div = 'plotly-graph-div' in reply
        has_visualization = has_plotly_script or has_plotly_div
        
        print(f"Visualization detected: {has_visualization}")
        
        return jsonify({
            "reply": reply,
            "has_visualization": has_visualization
        })
        
    except Exception as e:
        print(f"Error during query: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            "reply": "Sorry, I encountered an error. Please try again.",
            "has_visualization": False
        })


# ====================== SYSTEM STATUS ======================
@app.route("/status", methods=["GET"])
def status():
    """Check system status."""
    return jsonify({
        "router_agent": router_agent is not None,
        "sql_agent": sql_agent is not None,
        "viz_agent": viz_agent is not None,
        "analytics_agent": analytics_agent is not None,
        "document_agent": document_agent is not None,
        "database_loaded": engine is not None,
        "schema_cached": schema_cache is not None,
        "vector_index_loaded": vector_index is not None,
        "cache_stats": query_cache.stats() if query_cache else {}
    })


# ====================== FORCE REBUILD ======================
@app.route("/rebuild", methods=["POST"])
def rebuild():
    try:
        initialize_system()
        return jsonify({"success": True, "message": "System rebuilt!"})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


if __name__ == "__main__":
    print("\n" + "="*70)
    print("🚀 Starting Optimized Multi-Agent Company RAG Chatbot")
    print("="*70)
    
    # CRITICAL: Initialize the entire system BEFORE starting Flask
    print("\n📦 Initializing system components...")
    try:
        initialize_system()
        print("✓ System initialization complete!")
    except Exception as e:
        print(f"⚠️  Warning: Initialization error: {e}")
        print("⚠️  Some features may not work until database is uploaded")
    
    print("\n✓ Flask server starting...")
    print("✓ Multi-agent routing enabled")
    print("✓ Schema caching active")
    print("✓ Query caching enabled")
    print("\n→ Go to http://localhost:5000")
    print("="*70 + "\n")
    
    app.run(debug=True, port=5000)