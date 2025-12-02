# app.py
from flask import Flask, request, jsonify, render_template
from rag_agent import answer_query
import os

app = Flask(__name__)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    user_message = request.json.get("message", "").strip()
    if not user_message:
        return jsonify({"reply": "Please ask a question."})
    
    try:
        reply = answer_query(user_message)
    except Exception as e:
        reply = "Sorry, something went wrong. Please try again."
    
    return jsonify({"reply": reply})

if __name__ == "__main__":
    print("Starting Company Chatbot Prototype...")
    app.run(debug=True, port=5000)