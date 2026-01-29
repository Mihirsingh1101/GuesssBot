import os
import glob
import pickle
import requests
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# -------------------------------
# CONFIG
# -------------------------------
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
OPENROUTER_MODEL = "mistralai/mistral-7b-instruct"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

# PATHS
DATA_DIR = "data"
FAISS_DIR = "faiss_store"
INDEX_FILE = os.path.join(FAISS_DIR, "index.faiss")
META_FILE = os.path.join(FAISS_DIR, "meta.pkl")

# API KEY (Hardcoded as requested)
API_KEY = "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"

# -------------------------------
# EMBEDDINGS
# -------------------------------
print("🔹 Loading embedding model...")
embedder = SentenceTransformer(EMBED_MODEL)

# -------------------------------
# VECTOR STORE
# -------------------------------
class VectorStore:
    def __init__(self):
        # We strictly force loading from disk.
        # We do NOT check for 'data/' folder anymore.
        print(f"🔹 targeted index file: {INDEX_FILE}")
        
        if not os.path.exists(INDEX_FILE):
            raise FileNotFoundError(f"❌ CRITICAL ERROR: Could not find '{INDEX_FILE}'. Please make sure the file exists in the folder.")
            
        self.load_from_disk()

    def load_from_disk(self):
        print("Loading FAISS index...")
        self.index = faiss.read_index(INDEX_FILE)
        
        # We attempt to load the text metadata.
        # RAG needs this to know what the vectors represent.
        if os.path.exists(META_FILE):
            with open(META_FILE, "rb") as f:
                self.texts = pickle.load(f)
            print(f"✅ Successfully loaded {len(self.texts)} documents from {FAISS_DIR}")
        else:
            print("⚠️ WARNING: 'index.faiss' was found, but 'meta.pkl' is missing!")
            print("The bot will find matches but won't know what text they correspond to.")
            self.texts = ["Error: Metadata missing"] * self.index.ntotal

    def search(self, query, k=4):
        # 1. Convert user question into a vector
        q_emb = embedder.encode([query], normalize_embeddings=True).astype("float32")
        
        # 2. Search FAISS index (Returns distances D and indices I)
        D, I = self.index.search(q_emb, k)
        
        # 3. Use indices (I) to grab the ACTUAL text from meta.pkl
        results = []
        for i in I[0]:
            if i != -1 and i < len(self.texts):
                results.append(self.texts[i])
        
        # DEBUG: See what was found in your terminal
        print(f"🔎 Found {len(results)} relevant chunks in FAISS.")
        return results
# -------------------------------
# OPENROUTER CALL
# -------------------------------
def call_openrouter(prompt, max_tokens=300):
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost",
        "X-Title": "GuesssBot"
    }

    payload = {
        "model": OPENROUTER_MODEL,
        "messages": [
            {"role": "system", "content": "You are a helpful assistant. Answer strictly based on the provided context."},
            {"role": "user", "content": prompt}
        ],
        "max_tokens": max_tokens,
        "temperature": 0.6
    }

    try:
        r = requests.post(OPENROUTER_URL, json=payload, headers=headers, timeout=60)
        if r.status_code == 401:
            return "❌ API Key Rejected: The key you provided is invalid or revoked."
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]
    except Exception as e:
        return f"Error: {e}"

# -------------------------------
# RAG LOGIC
# -------------------------------
def answer_question(vs, question):
    # Retrieve the top 4 matching text pieces
    contexts = vs.search(question, k=4)
    
    if not contexts:
        return "I couldn't find any relevant information in the local database."

    # Build the context block
    context_block = "\n---\n".join(contexts)

    # STRICT PROMPT: Forces the model to use the context only
    prompt = f"""You are a helpful assistant. Use ONLY the provided context below to answer the question.
If the answer is not in the context, strictly say "I do not have information on this in my database."

---
CONTEXT:
{context_block}
---

QUESTION: {question}

ANSWER:"""

    return call_openrouter(prompt)