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
        # 1. Try to load existing FAISS index
        if os.path.exists(INDEX_FILE) and os.path.exists(META_FILE):
            print(f"✅ Found existing index in '{FAISS_DIR}'. Loading...")
            self.load_from_disk()
        
        # 2. If not found, build from 'data/' folder
        else:
            print(f"⚠️ No index found. Building from text files in '{DATA_DIR}'...")
            self.build_from_data()

    def build_from_data(self):
        # Create directories if they don't exist
        os.makedirs(DATA_DIR, exist_ok=True)
        os.makedirs(FAISS_DIR, exist_ok=True)

        # Read all .txt files
        file_paths = glob.glob(os.path.join(DATA_DIR, "*.txt"))
        
        if not file_paths:
            # Fallback dummy data so code doesn't crash if folder is empty
            print("⚠️ No .txt files found in data folder! Using dummy data.")
            self.texts = ["Welcome to the RAG bot.", "Please add .txt files to the data folder."]
        else:
            self.texts = []
            for path in file_paths:
                with open(path, "r", encoding="utf-8") as f:
                    content = f.read().strip()
                    if content:
                        self.texts.append(content)
            print(f"📄 Loaded {len(self.texts)} documents from text files.")

        # Create Embeddings
        print("⏳ Creating embeddings (this may take a moment)...")
        embeddings = embedder.encode(self.texts, normalize_embeddings=True)
        
        # Create FAISS Index
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)
        
        # Save to disk
        self.save_to_disk()

    def save_to_disk(self):
        print("💾 Saving index to disk...")
        faiss.write_index(self.index, INDEX_FILE)
        with open(META_FILE, "wb") as f:
            pickle.dump(self.texts, f)
        print("✅ Index saved.")

    def load_from_disk(self):
        self.index = faiss.read_index(INDEX_FILE)
        with open(META_FILE, "rb") as f:
            self.texts = pickle.load(f)

    def search(self, query, k=4):
        q_emb = embedder.encode([query], normalize_embeddings=True)
        _, idxs = self.index.search(q_emb, k)
        
        results = []
        for i in idxs[0]:
            if i < len(self.texts) and i >= 0:
                results.append(self.texts[i])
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
    contexts = vs.search(question, k=4)
    context_block = "\n\n".join(contexts)

    prompt = f"""
Context:
{context_block}

Question:
{question}

Answer clearly and concisely.
"""
    return call_openrouter(prompt)