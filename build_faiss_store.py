import os
import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# -------------------------------
# CONFIG
# -------------------------------
DATA_DIR="data"
FAISS_DIR="faiss_store"

INDEX_FILE=os.path.join(FAISS_DIR,"index.faiss")
META_FILE=os.path.join(FAISS_DIR,"meta.pkl")

EMBED_MODEL="sentence-transformers/all-MiniLM-L6-v2"

# -------------------------------
# LOAD EMBEDDING MODEL
# -------------------------------
print("🔹 Loading embedding model...")
embedder=SentenceTransformer(EMBED_MODEL)

# -------------------------------
# LOAD TEXT FILES (DETERMINISTIC)
# -------------------------------
texts=[]
metadatas=[]

print("🔹 Reading data files...")

for fname in sorted(os.listdir(DATA_DIR)):
    path=os.path.join(DATA_DIR,fname)

    if not os.path.isfile(path):
        continue
    if not fname.lower().endswith(".txt"):
        continue

    with open(path,"r",encoding="utf-8",errors="ignore") as f:
        content=f.read().strip()

    if not content:
        continue

    texts.append(content)
    metadatas.append({"source":fname})

if not texts:
    raise RuntimeError("No valid .txt files found in data/")

print(f"✅ Loaded {len(texts)} documents")

# -------------------------------
# CREATE EMBEDDINGS
# -------------------------------
print("🔹 Creating embeddings locally...")

embeddings=embedder.encode(
    texts,
    normalize_embeddings=True,
    show_progress_bar=True
).astype("float32")

dim=embeddings.shape[1]
print(f"✅ Embedding dimension: {dim}")

# -------------------------------
# BUILD FAISS INDEX (COSINE SIM)
# -------------------------------
print("🔹 Building FAISS index...")

index=faiss.IndexFlatIP(dim)
index.add(embeddings)

# -------------------------------
# SAVE TO DISK
# -------------------------------
os.makedirs(FAISS_DIR,exist_ok=True)

faiss.write_index(index,INDEX_FILE)

with open(META_FILE,"wb") as f:
    pickle.dump(
        {
            "texts":texts,
            "metadatas":metadatas
        },
        f
    )

print("✅ FAISS index saved successfully")
print(f"   → {INDEX_FILE}")
print(f"   → {META_FILE}")

