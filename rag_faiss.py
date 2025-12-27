# -*- coding: utf-8 -*-
import argparse
from pathlib import Path
from typing import List, Dict

# LangChain components for local RAG
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import SentenceTransformerEmbeddings

# Transformers for language model
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

# --- CONFIGURATION ---

# Model and path configuration
DEFAULT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_GEN_MODEL = "google/flan-t5-base"
FAISS_STORE_PATH = "./faiss_store"  # The folder where the local index will be saved

# --- DATA LOADING AND CHUNKING ---

def loader(data_dir: Path) -> List[Dict[str, str]]:
    """Loads text files from a directory into a list of dictionaries."""
    docs = []
    paths = sorted(Path(data_dir).glob("*.txt"))
    for p in paths:
        if p.exists() and p.is_file():
            docs.append({
                "text": p.read_text(encoding="utf-8", errors="ignore"),
                "source": p.name
            })
    if not docs:
        raise FileNotFoundError(f"No text files found in {Path(data_dir).resolve()}")
    return docs

def build_chunks(docs: List[Dict[str, str]], chunk_size: int = 800, chunk_overlap: int = 150):
    """Creates chunks from documents while preserving metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""]
    )
    texts = [d["text"] for d in docs]
    metadatas = [{"source": d["source"]} for d in docs]
    return splitter.create_documents(texts, metadatas=metadatas)

# --- FAISS VECTOR STORE FUNCTIONS (NO API KEYS NEEDED) ---

def build_faiss_store(chunks):
    """
    (Phase 1: Indexing)
    Embeds documents and saves them to a local FAISS index.
    Run this function once to create your index file.
    """
    print("Initializing embeddings model...")
    embeddings = SentenceTransformerEmbeddings(model_name=DEFAULT_EMBED_MODEL)

    print(f"Building FAISS index from {len(chunks)} chunks...")
    vectorstore = FAISS.from_documents(chunks, embeddings)

    print(f"Saving FAISS index to disk at '{FAISS_STORE_PATH}'...")
    Path(FAISS_STORE_PATH).mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(FAISS_STORE_PATH)
    print("Index saved successfully.")

def load_faiss_store():
    """
    (Phase 2: Retrieval)
    Loads an existing local FAISS index for querying.
    This is what your live application will use.
    """
    print(f"Loading FAISS index from '{FAISS_STORE_PATH}'...")
    embeddings = SentenceTransformerEmbeddings(model_name=DEFAULT_EMBED_MODEL)
    
    # allow_dangerous_deserialization is required for loading FAISS with LangChain
    vectorstore = FAISS.load_local(FAISS_STORE_PATH, embeddings, allow_dangerous_deserialization=True)
    print("Index loaded successfully.")
    return vectorstore

# --- GENERATION AND ANSWERING ---

def make_generator(model_name: str = DEFAULT_GEN_MODEL):
    """Loads and initializes the text generation pipeline."""
    print(f"Loading generator model '{model_name}'...")
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return pipeline("text2text-generation", model=mdl, tokenizer=tok, device=-1)

def format_prompt(question: str, contexts):
    """Formats the prompt with high-quality instructions."""
    context_block = "\n\n".join([d.page_content for d in contexts])
    return (
        "You are a highly knowledgeable assistant.\n"
        "Your task is to answer the question using ONLY the information provided in the context below.\n\n"
        "INSTRUCTIONS:\n"
        "- Provide a detailed and well-structured answer.\n"
        "- Do NOT add information that is not supported by the context.\n"
        "- If the context does not contain the answer, explicitly state that you do not know.\n\n"
        "Context:\n"
        f"{context_block}\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )

def answer_question(vs, generator, question: str, k: int = 4, max_new_tokens: int = 256):
    """Retrieves context, formats prompt, and generates an answer."""
    contexts = vs.similarity_search(question, k=k)
    prompt = format_prompt(question, contexts)

    out = generator(
        prompt,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.6
    )

    text = out[0]["generated_text"]
    sources = [d.metadata.get("source", "") for d in contexts]
    return text, sources

# --- MAIN EXECUTION BLOCK (FOR COMMAND-LINE USE) ---

def main():
    ap = argparse.ArgumentParser(description="CLI for FAISS-based RAG system")
    subparsers = ap.add_subparsers(dest="command", required=True)

    parser_build = subparsers.add_parser("build", help="Load, chunk, and build a local FAISS index.")
    parser_build.add_argument("--data_dir", default="./data", help="Folder with .txt files.")

    parser_ask = subparsers.add_parser("ask", help="Ask a question using the local index.")
    parser_ask.add_argument("--question", required=True, help="Question to ask.")

    args = ap.parse_args()

    if args.command == "build":
        docs_dict = loader(Path(args.data_dir))
        chunks = build_chunks(docs_dict)
        build_faiss_store(chunks)

    elif args.command == "ask":
        vector_store = load_faiss_store()
        generator = make_generator()
        answer, sources = answer_question(
            vector_store,
            generator,
            args.question
        )
        print("\n=== Answer ===\n", answer.strip())
        print("\n=== Sources Used ===\n", list(set(sources)))

if __name__ == "__main__":
    main()