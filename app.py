# app.py — FINAL WORKING VERSION (Dec 2025)
# Works perfectly with the simplified rag_agent.py

from flask import Flask, request, jsonify, render_template
from rag_agent import *
import os

app = Flask(__name__)
UPLOAD_DOCS_FOLDER = "data/policies"
UPLOAD_DB_FOLDER = "data/databases"
os.makedirs(UPLOAD_DOCS_FOLDER, exist_ok=True)
os.makedirs(UPLOAD_DB_FOLDER, exist_ok=True)
# app.config['UPLOAD_FOLDER'] = UPLOAD_DOCS_FOLDER


@app.route("/")
def index():
    return render_template("index.html")  # No more connections to show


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
    add_new_document(save_path)
    
    return jsonify({
        "success": True,
        "message": f"Document '{file.filename}' added and searchable!"
    })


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
    upload_database_file(temp_path)
    
    return jsonify({
        "success": True,
        "message": f"Database '{file.filename}' is now active!",
        "filename": "company.db"
    })


# ====================== CHAT ======================
@app.route("/chat", methods=["POST"])
def chat():
    user_message = request.json.get("message", "").strip()
    if not user_message:
        return jsonify({"reply": "Please type a question."})

    try:
        reply = answer_query(user_message)
        
        # Better detection for Plotly visualizations
        # Check for multiple Plotly indicators
        has_plotly_script = 'plotly' in reply.lower() and '<script' in reply
        has_plotly_div = 'plotly-graph-div' in reply
        has_viz_markers = '<div>' in reply and '</script>' in reply
        
        has_visualization = has_plotly_script or has_plotly_div or has_viz_markers
        
        # Log for debugging
        print(f"Visualization detected: {has_visualization}")
        if has_visualization:
            print(f"Reply contains Plotly elements")
        
        return jsonify({
            "reply": reply,
            "has_visualization": has_visualization
        })
        
    except Exception as e:
        print("Error during query:", e)
        import traceback
        traceback.print_exc()
        return jsonify({
            "reply": "Sorry, I encountered an error. Please try again.",
            "has_visualization": False
        })

# ====================== OPTIONAL: FORCE REBUILD ======================
@app.route("/rebuild", methods=["POST"])
def rebuild():
    rebuild_agent()
    return jsonify({"success": True, "message": "Agent rebuilt!"})


if __name__ == "__main__":
    print("Starting Company RAG Chatbot...")
    print("→ Documents: persistent + instantly usable after upload")
    print("→ SQL Server: hard-coded and working (DPR_db on TANAV)")
    print("→ Go to http://localhost:5000")
    app.run(debug=True, port=5000)