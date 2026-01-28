import logging
# 1. SILENCE THE "UNEXPECTED" MODEL WARNINGS
logging.getLogger("transformers").setLevel(logging.ERROR)

from flask import Flask, request, jsonify
from flask_cors import CORS
from waitress import serve
import rag_pipeline_2 as rag

app = Flask(__name__)
CORS(app)

# -------------------------------
# INITIALIZE VECTOR STORE
# -------------------------------
# 2. FIX: We do not pass 'texts' anymore.
# The pipeline automatically loads the index from your 'faiss_store' folder.
print("🔹 Initializing Vector Store...")
vector_store = rag.VectorStore()

# -------------------------------
# ROUTES
# -------------------------------
@app.route("/", methods=["GET"])
def root():
    return "OK", 200

@app.route("/ask", methods=["POST"])
def ask():
    data = request.json
    if not data or "question" not in data:
        return jsonify({"error": "Missing question"}), 400

    try:
        answer = rag.answer_question(vector_store, data["question"])
        return jsonify({"answer": answer})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# -------------------------------
# START SERVER
# -------------------------------
if __name__ == "__main__":
    print("🚀 Starting OpenRouter RAG server on 0.0.0.0:7860")
    serve(app, host="0.0.0.0", port=7860)
