# -*- coding: utf-8 -*-

import argparse
from pathlib import Path
from typing import List, Dict

# -------------------------------
# LangChain (UPDATED IMPORTS)
# -------------------------------
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# -------------------------------
# Transformers (Generation)
# -------------------------------
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

# -------------------------------
# CONFIGURATION
# -------------------------------
DEFAULT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_GEN_MODEL = "google/flan-t5-base"
FAISS_STORE_PATH = "./faiss_store"

# -------------------------------
# DATA LOADING
# -------------------------------
def loader(data_dir: Path) -> List[Dict[str, str]]:
    """Load .txt files from a directory."""
    docs = []
    paths = sorted(data_dir.glob("*.txt"))

    for p in paths:
        if p.is_file():
            docs.append({
                "text": p.read_text(encoding="utf-8", errors="ignore"),
                "source": p.name
            })

    if not docs:
        raise FileNotFoundError(f"No .txt files found in {data_dir.resolve()}")

    return docs


# -------------------------------
# CHUNKING
# -------------------------------
def build_chunks(
    docs: List[Dict[str, str]],
    chunk_size: int = 800,
    chunk_overlap: int = 150
):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""]
    )

    texts = [d["text"] for d in docs]
    metadatas = [{"source": d["source"]} for d in docs]

    return splitter.create_documents(texts, metadatas=metadatas)


# -------------------------------
# FAISS VECTOR STORE
# -------------------------------
def build_faiss_store(chunks):
    """Build and save FAISS index."""
    print("🔹 Initializing embedding model...")

    embeddings = HuggingFaceEmbeddings(
        model_name=DEFAULT_EMBED_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    print(f"🔹 Building FAISS index from {len(chunks)} chunks...")
    vectorstore = FAISS.from_documents(chunks, embeddings)

    Path(FAISS_STORE_PATH).mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(FAISS_STORE_PATH)

    print("✅ FAISS index saved successfully.")


def load_faiss_store():
    """Load existing FAISS index."""
    print(f"🔹 Loading FAISS index from '{FAISS_STORE_PATH}'...")

    embeddings = HuggingFaceEmbeddings(
        model_name=DEFAULT_EMBED_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    vectorstore = FAISS.load_local(
        FAISS_STORE_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

    print("✅ FAISS index loaded.")
    return vectorstore


# -------------------------------
# GENERATOR
# -------------------------------
def make_generator(model_name: str = DEFAULT_GEN_MODEL):
    """Load text generation pipeline (CPU-safe)."""
    print(f"🔹 Loading generator model '{model_name}'...")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    return pipeline(
        "text2text-generation",
        model=model,
        tokenizer=tokenizer,
        device=-1  # CPU (HF Spaces safe)
    )


# -------------------------------
# PROMPT
# -------------------------------
def format_prompt(question: str, contexts):
    context_block = "\n\n".join([d.page_content for d in contexts])

    return (
        "You are a knowledgeable assistant.\n"
        "Answer the question using ONLY the information provided below.\n\n"
        "Rules:\n"
        "- Be clear and structured\n"
        "- Do NOT hallucinate\n"
        "- If the answer is not present, say you don't know\n\n"
        "Context:\n"
        f"{context_block}\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )


# -------------------------------
# QA PIPELINE
# -------------------------------
def answer_question(
    vector_store,
    generator,
    question: str,
    k: int = 4,
    max_new_tokens: int = 256
):
    contexts = vector_store.similarity_search(question, k=k)
    prompt = format_prompt(question, contexts)

    output = generator(
        prompt,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.6
    )

    answer = output[0]["generated_text"]
    sources = [d.metadata.get("source", "") for d in contexts]

    return answer, sources


# -------------------------------
# CLI SUPPORT
# -------------------------------
def main():
    ap = argparse.ArgumentParser("FAISS-based RAG")
    sub = ap.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="Build FAISS index")
    p_build.add_argument("--data_dir", default="./data")

    p_ask = sub.add_parser("ask", help="Ask a question")
    p_ask.add_argument("--question", required=True)

    args = ap.parse_args()

    if args.command == "build":
        docs = loader(Path(args.data_dir))
        chunks = build_chunks(docs)
        build_faiss_store(chunks)

    elif args.command == "ask":
        vs = load_faiss_store()
        gen = make_generator()
        answer, sources = answer_question(vs, gen, args.question)

        print("\n=== ANSWER ===\n", answer.strip())
        print("\n=== SOURCES ===\n", list(set(sources)))


if __name__ == "__main__":
    main()