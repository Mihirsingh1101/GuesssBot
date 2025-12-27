from flask import Flask, request, jsonify
from flask_cors import CORS
from waitress import serve
import os

# -------------------------------------------------------------------
# 1. IMPORT THE NEW FAISS-BASED RAG SCRIPT
# -------------------------------------------------------------------
import rag_faiss as rag

app = Flask(__name__)
CORS(app) # Enable Cross-Origin Resource Sharing

# -------------------------------------------------------------------
# 2. LOAD MODELS ONCE AT STARTUP
# The server will not be ready until these models are loaded into memory.
# -------------------------------------------------------------------
print("--- Initializing RAG system. This may take a moment... ---")

# Load the local FAISS vector store from disk
try:
    vector_store = rag.load_faiss_store()
except Exception as e:
    print(f"!!! CRITICAL ERROR: Failed to load FAISS index. Did you run 'python rag_faiss.py build' first?")
    print(f"Error details: {e}")
    vector_store = None

# Load the text generation model
generator = rag.make_generator()

print("--- RAG system is ready. Starting web server... ---")


@app.route('/ask', methods=['POST'])
def ask_question_endpoint():
    """
    This is the API endpoint that receives questions from the frontend
    and uses the pre-loaded models to generate an answer.
    """
    if vector_store is None:
        return jsonify({'error': 'Vector store is not available. Check server logs.'}), 503

    if not request.json or 'question' not in request.json:
        return jsonify({'error': 'Missing question in request body'}), 400

    question = request.json['question']
    print(f"Received question: {question}")

    try:
        # Get the answer and sources using the pre-loaded components
        answer, sources = rag.answer_question(
            vector_store,
            generator,
            question,
            k=4,
            max_new_tokens=300
        )

        # Return both the answer and the sources used
        return jsonify({
            'answer': answer.strip(),
            'sources': list(set(sources))
        })

    except Exception as e:
        print(f"!!! AN ERROR OCCURRED: {e}")
        return jsonify({'error': f'An internal server error occurred. Details: {str(e)}'}), 500


if __name__ == '__main__':
    # Get port from environment variable, defaulting to 8080 for local testing
    port = int(os.environ.get('PORT', 8080))
    host = '0.0.0.0'

    print(f"--- Starting Waitress server on {host}:{port} ---")
    serve(app, host=host, port=port)