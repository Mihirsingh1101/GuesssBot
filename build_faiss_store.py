import os
import glob
import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# -------------------------------
# CONFIG
# -------------------------------
# Your data folder
DATA_DIR = "data"
# Where to save the FAISS index
FAISS_DIR = "faiss_store"
# Model (Must match what you use in app.py)
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Chunking settings
CHUNK_SIZE = 500  # Characters per chunk
CHUNK_OVERLAP = 50  # Overlap to preserve context between chunks

# -------------------------------
# 1. LOAD MODEL
# -------------------------------
print(f"🔹 Loading model: {EMBED_MODEL}...")
embedder = SentenceTransformer(EMBED_MODEL)

# -------------------------------
# 2. READ & CHUNK DATA
# -------------------------------
def chunk_text(text, chunk_size, overlap):
    """Splits long text into smaller overlapping chunks."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        # Move forward, but backstep by overlap
        start += chunk_size - overlap
    return chunks

print(f"🔹 Reading files from '{DATA_DIR}/'...")
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)
    print(f"⚠️ Created '{DATA_DIR}' folder. Please put your .txt files there and run this again.")
    exit()

txt_files = glob.glob(os.path.join(DATA_DIR, "*.txt"))
if not txt_files:
    print(f"❌ No .txt files found in '{DATA_DIR}'. Add some files!")
    exit()

all_chunks = []
doc_count = 0

for filepath in txt_files:
    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read().strip()
        
    if not text:
        continue
        
    # Create chunks for this file
    file_chunks = chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)
    
    # Add to master list (you can optionally add metadata here like filename)
    all_chunks.extend(file_chunks)
    doc_count += 1
    print(f"   -> Processed '{os.path.basename(filepath)}': {len(file_chunks)} chunks")

print(f"✅ Total: {len(all_chunks)} chunks from {doc_count} files.")

# -------------------------------
# 3. GENERATE EMBEDDINGS
# -------------------------------
print("🔹 Generating embeddings (this may take a while)...")
embeddings = embedder.encode(all_chunks, normalize_embeddings=True)
embeddings = np.array(embeddings).astype("float32")

# -------------------------------
# 4. SAVE TO FAISS
# -------------------------------
print("🔹 Saving to FAISS...")
if not os.path.exists(FAISS_DIR):
    os.makedirs(FAISS_DIR)

# Create Index
dim = embeddings.shape[1]
index = faiss.IndexFlatIP(dim)
index.add(embeddings)

# Save Index
index_path = os.path.join(FAISS_DIR, "index.faiss")
faiss.write_index(index, index_path)

# Save Metadata (The actual text chunks)
meta_path = os.path.join(FAISS_DIR, "meta.pkl")
with open(meta_path, "wb") as f:
    pickle.dump(all_chunks, f)

print("\n🎉 SUCCESS!")
print(f"Saved {index.ntotal} vectors to '{FAISS_DIR}'")
print("You can now run 'python app.py'")

