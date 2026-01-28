import os
import requests
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# -------------------------------
# CONFIG
# -------------------------------
EMBED_MODEL="sentence-transformers/all-MiniLM-L6-v2"
OPENROUTER_MODEL="mistralai/mistral-7b-instruct"
OPENROUTER_URL="https://openrouter.ai/api/v1/chat/completions"

API_KEY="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"
if not API_KEY:
    raise RuntimeError("OPENROUTER_API_KEY not set")

# -------------------------------
# EMBEDDINGS
# -------------------------------
embedder=SentenceTransformer(EMBED_MODEL)

# -------------------------------
# VECTOR STORE
# -------------------------------
class VectorStore:
    def __init__(self,texts):
        self.texts=texts
        self.embeddings=embedder.encode(texts,normalize_embeddings=True)
        dim=self.embeddings.shape[1]
        self.index=faiss.IndexFlatIP(dim)
        self.index.add(self.embeddings)

    def search(self,query,k=4):
        q_emb=embedder.encode([query],normalize_embeddings=True)
        _,idxs=self.index.search(q_emb,k)
        return [self.texts[i] for i in idxs[0]]

# -------------------------------
# OPENROUTER CALL
# -------------------------------
def call_openrouter(prompt,max_tokens=300):
    headers={
        "Authorization":f"Bearer {API_KEY}",
        "Content-Type":"application/json",
        "HTTP-Referer":"http://localhost",
        "X-Title":"GuesssBot"
    }

    payload={
        "model":OPENROUTER_MODEL,
        "messages":[
            {"role":"system","content":"Use only the provided context."},
            {"role":"user","content":prompt}
        ],
        "max_tokens":max_tokens,
        "temperature":0.6
    }

    r=requests.post(OPENROUTER_URL,json=payload,headers=headers,timeout=60)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]

# -------------------------------
# RAG
# -------------------------------
def answer_question(vs,question):
    contexts=vs.search(question,k=4)
    context_block="\n\n".join(contexts)

    prompt=f"""
Context:
{context_block}

Question:
{question}

Answer clearly and concisely.
"""
    return call_openrouter(prompt)
