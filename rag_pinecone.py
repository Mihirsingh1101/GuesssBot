# -*- coding: utf-8 -*-
import argparse
from pathlib import Path
from typing import List, Dict

# LangChain components
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_pinecone import PineconeVectorStore
from langchain_community.embeddings import SentenceTransformerEmbeddings

# Transformers for language model
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

# Pinecone client
from pinecone import Pinecone

# --- CONFIGURATION ---

# IMPORTANT: Make a separate api_key.py file with your Pinecone key
# For example:
# # api_key.py
# pinecone_api_key = "YOUR_API_KEY_HERE"

# Model and path configuration
DEFAULT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_GEN_MODEL = "google/flan-t5-base"
PINECONE_INDEX_NAME = "guesss"  # Make sure this index exists in your Pinecone project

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

# --- PINECONE VECTOR STORE FUNCTIONS ---

def upload_to_pinecone(chunks):
    """
    (Phase 1: Ingestion)
    Embeds documents and uploads them to a Pinecone index.
    Run this function once to populate your index.
    """
    print("Initializing embeddings model...")
    embeddings = SentenceTransformerEmbeddings(model_name=DEFAULT_EMBED_MODEL)

    print(f"Uploading {len(chunks)} chunks to Pinecone index '{PINECONE_INDEX_NAME}'...")
    # This command creates embeddings and uploads them.
    PineconeVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        index_name=PINECONE_INDEX_NAME,
        pinecone_api_key=api_key.pinecone_api_key,
    )
    print("Upload complete.")

def get_pinecone_vectorstore():
    """
    (Phase 2: Retrieval)
    Connects to an existing Pinecone index for querying.
    This is what your live application will use.
    """
    print("Connecting to existing Pinecone index...")
    embeddings = SentenceTransformerEmbeddings(model_name=DEFAULT_EMBED_MODEL)
    # The Pinecone client is implicitly initialized here
    vectorstore = PineconeVectorStore.from_existing_index(
        index_name=PINECONE_INDEX_NAME,
        embedding=embeddings,
        pinecone_api_key=api_key.pinecone_api_key,
    )
    return vectorstore

# --- GENERATION AND ANSWERING ---

def make_generator(model_name: str = DEFAULT_GEN_MODEL):
    """Loads and initializes the text generation pipeline."""
    print(f"Loading generator model '{model_name}'...")
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return pipeline("text2text-generation", model=mdl, tokenizer=tok, device=-1)

def format_prompt(question: str, contexts):
    """Formats the prompt with your high-quality instructions."""
    context_block = "\n\n".join([d.page_content for d in contexts])
    return (
        "You are a highly knowledgeable technical assistant.\n"
        "Your task is to answer the question using ONLY the information provided in the context below.\n\n"
        "INSTRUCTIONS:\n"
        "- Carefully read and synthesize all relevant parts of the context.\n"
        "- Provide a detailed, well-structured, and comprehensive answer.\n"
        "- Explain concepts step-by-step where applicable.\n"
        "- If the answer requires multiple points, organize them logically (paragraphs or bullet points).\n"
        "- Do NOT add information that is not supported by the context.\n"
        "- If the context does not contain sufficient information to answer the question fully, explicitly state what is missing and say you do not know.\n\n"
        "Context:\n"
        f"{context_block}\n\n"
        f"Question: {question}\n\n"
        "Answer (detailed and context-grounded):"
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

# --- MAIN EXECUTION ---

def main():
    ap = argparse.ArgumentParser(description="CLI for Pinecone-based RAG system")
    subparsers = ap.add_subparsers(dest="command", required=True)

    # Sub-command for uploading data to Pinecone
    parser_upload = subparsers.add_parser("upload", help="Load, chunk, and upload data to Pinecone.")
    parser_upload.add_argument("--data_dir", default="./data", help="Folder with .txt files.")

    # Sub-command for asking a question
    parser_ask = subparsers.add_parser("ask", help="Ask a question to the RAG system.")
    parser_ask.add_argument("--question", required=True, help="Question to ask.")
    parser_ask.add_argument("--k", type=int, default=4, help="Top-k chunks to retrieve.")
    parser_ask.add_argument("--max_new_tokens", type=int, default=256)

    args = ap.parse_args()

    if args.command == "upload":
        docs_dict = loader(Path(args.data_dir))
        chunks = build_chunks(docs_dict)
        upload_to_pinecone(chunks)

    elif args.command == "ask":
        vector_store = get_pinecone_vectorstore()
        generator = make_generator()
        answer, sources = answer_question(
            vector_store,
            generator,
            args.question,
            k=args.k,
            max_new_tokens=args.max_new_tokens
        )
        print("\n=== Answer ===\n")
        print(answer.strip())
        print("\n=== Sources Used ===\n")
        print(list(set(sources)))

if __name__ == "__main__":
    main()