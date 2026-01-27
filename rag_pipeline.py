

import argparse
from pathlib import Path
from typing import List

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import SentenceTransformerEmbeddings
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

from pathlib import Path
from typing import List, Dict

from langchain_core.documents import Document

from typing import List, Dict,Tuple
from pinecone import Pinecone

from langchain_pinecone import PineconeVectorStore


import api_key

DEFAULT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_GEN_MODEL = "google/flan-t5-base"

Path_2 = Path("/home/shresth-jha/GuesssBot/data")   # NOT a string

from typing import List, Dict

def loader(
    data_dir: Path,
    files: List[Path] = None
) -> List[Dict[str, str]]:

    docs = []
    l=[]

    paths = files if files is not None else sorted(Path(data_dir).glob("*.txt"))

    for p in paths:
        if p.exists() and p.is_file():
            docs.append({
                "text": p.read_text(encoding="utf-8", errors="ignore"),
                "source": p.name
            })
            l.append(p.name)

    if not docs:
        raise FileNotFoundError(
            f"No text files found in {Path(data_dir).resolve()} or provided via files"
        )

    return docs,l

text,l = loader(Path_2)

print(l)

def build_chunks_dict(
    docs: List[Dict[str, str]],
    chunk_size: int = 600,
    chunk_overlap: int = 200
):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""]
    )

    texts = [d["text"] for d in docs]
    metadatas = [{"source": d["source"]} for d in docs]

    return splitter.create_documents(texts, metadatas=metadatas)

chunks=build_chunks_dict(text)

len(chunks)

FAISS_DIR = Path("./faiss_store")

def build_vectorstore(docs):
    embeddings = SentenceTransformerEmbeddings(
        model_name=DEFAULT_EMBED_MODEL
    )

    vs = FAISS.from_documents(docs, embeddings)

    # Persist to disk
    FAISS_DIR.mkdir(parents=True, exist_ok=True)
    vs.save_local(FAISS_DIR)

    return vs

vs=build_vectorstore(chunks)

"""def load_pinecone_vectorstore():
    pc = Pinecone(api_key=api_key.pine_cone)
    index = pc.Index("guesss")

    embeddings = SentenceTransformerEmbeddings(
        model_name=DEFAULT_EMBED_MODEL
    )

    vectorstore = PineconeVectorStore(
        index=index,
        embedding=embeddings
    )

    return vectorstore
"load_pinecone_vectorstore()"
DEFAULT_EMBED_MODEL = ""
INDEX_NAME = "guesss"   # must exactly match your Pinecone index name

def build_vectorstore(chunks):
    # Initialize Pinecone client (NEW SDK)
    pc = Pinecone(api_key=api_key.pine_cone)

    # Connect to existing index
    index = pc.Index(guesss)

    # Same embedding model used during ingestion
    embeddings = SentenceTransformerEmbeddings(
        model_name=DEFAULT_EMBED_MODEL
    )

    # Wrap Pinecone index with LangChain vectorstore
    vectorstore = PineconeVectorStore(
        index=index,
        embedding=embeddings
    )

    return vectorstore
api_key.pine_cone
pinecone_api_key=api_key.pine_cone

import os
import api_key

os.environ["PINECONE_API_KEY"] = api_key.pine_cone
os.environ["PINECONE_INDEX_NAME"] = "guesss"



DEFAULT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
INDEX_NAME = "guesss"

def build_vector_store(chunks):
    embeddings = SentenceTransformerEmbeddings(
        model_name=DEFAULT_EMBED_MODEL
    )

    PineconeVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        index_name=INDEX_NAME,
        pinecone_api_key=api_key.pine_cone,   # 🔑 THIS IS THE FIX
    )

    """

#build_vector_store(chunks)
#build_vector_store(chunks)
#build_vectorstore(build_chunks_dict(text))

def make_generator(model_name: str = DEFAULT_GEN_MODEL, device: int = -1):
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    gen = pipeline("text2text-generation", model=mdl, tokenizer=tok, device=device)
    return gen

def format_prompt(question: str, contexts):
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

def answer_question(
    vs,
    generator,
    question: str,
    k: int = 14,
    min_new_tokens: int = 80,
    max_new_tokens: int = 400
):
    contexts = vs.similarity_search(question, k=k)
    prompt = format_prompt(question, contexts)

    out = generator(
        prompt,
        min_new_tokens=min_new_tokens,
        max_new_tokens=max_new_tokens,
        do_sample= True,
        temperature=0.6

    )

    text = out[0]["generated_text"]
    sources = [d.metadata.get("source", "") for d in contexts]

    return text, contexts, sources

import argparse
from pathlib import Path

def main():
    ap = argparse.ArgumentParser(description="CLI-based RAG system")

    # ---- Query & data ----
    ap.add_argument("--question", required=True, help="Question to ask the RAG system.")
    ap.add_argument("--data_dir", default="./data", help="Folder with .txt files.")
    ap.add_argument("--files", nargs="*", help="Specific files to use (overrides data_dir)")

    # ---- Retrieval & chunking ----
    ap.add_argument("--k", type=int, default=6, help="Top-k chunks to retrieve")
    ap.add_argument("--chunk_size", type=int, default=600)
    ap.add_argument("--chunk_overlap", type=int, default=100)

    # ---- Generation ----
    ap.add_argument("--min_new_tokens", type=int, default=40)
    ap.add_argument("--max_new_tokens", type=int, default=256)

    args = ap.parse_args()

    # ---- Resolve paths ----
    data_dir = Path(args.data_dir)
    file_paths = [Path(f) for f in args.files] if args.files else None

    # ---- Load documents (DICT + METADATA) ----
    docs_dict, loaded_files = load_text_files_dict(data_dir, file_paths)

    # ---- Chunking (metadata preserved) ----
    docs = build_chunks_dict(
        docs_dict,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap
    )

    # ---- Build vector store ----
    vs = build_vectorstore(docs)

    # ---- Load generator ----
    generator = make_generator()

    # ---- Answer question ----
    answer, contexts, sources = answer_question(
        vs,
        generator,
        args.question,
        k=args.k,
        min_new_tokens=args.min_new_tokens,
        max_new_tokens=args.max_new_tokens
    )

    # ---- Output ----
    print("\n=== Answer ===\n")
    print(answer.strip())

    print("\n=== Retrieved Contexts ===")
    for i, d in enumerate(contexts, 1):
        src = d.metadata.get("source", "unknown")
        preview = d.page_content[:200].replace("\n", " ")
        print(f"[{i}] ({src}) {preview}...")

    print("\n=== Files Used ===")
    for f in loaded_files:
        print("-", f)

question = "who is javeed dar"
docs_dict, loaded_files = loader(Path("./data"))
docs = build_chunks_dict(docs_dict, chunk_size=600, chunk_overlap=100)
"vs = build_vectorstore(docs)"
generator = make_generator()

answer, contexts, sources = answer_question(
    vs,
    generator,
    question,
    k=6,
    min_new_tokens=40,
    max_new_tokens=256
)

print(answer)

if __name__ == "__main__":
    main()