"""Load PDFs from the manuals/ directory, chunk them, embed them, and
upsert them into a Pinecone index. Run this once up front, and again
whenever you add or change PDFs.
"""

import os
import sys

from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone, ServerlessSpec

from config import (
    EMBEDDING_MODEL,
    MANUALS_DIR,
    PINECONE_API_KEY,
    PINECONE_INDEX_NAME,
)


def load_pdfs(manuals_dir: str):
    if not os.path.isdir(manuals_dir):
        print(f"Directory '{manuals_dir}' does not exist.")
        return []

    pdf_files = sorted(f for f in os.listdir(manuals_dir) if f.lower().endswith(".pdf"))
    docs = []
    for fname in pdf_files:
        path = os.path.join(manuals_dir, fname)
        print(f"Loading {fname}...")
        docs.extend(PyPDFLoader(path).load())
    return docs


def ensure_index(pc: Pinecone, index_name: str, dimension: int):
    existing = {idx["name"] for idx in pc.list_indexes()}
    if index_name in existing:
        print(f"Using existing Pinecone index '{index_name}'.")
        return

    print(f"Creating Pinecone index '{index_name}' (dimension={dimension})...")
    pc.create_index(
        name=index_name,
        dimension=dimension,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )


def main():
    docs = load_pdfs(MANUALS_DIR)
    if not docs:
        print(
            f"No PDFs found in '{MANUALS_DIR}/'. Add some PDF files there and re-run this script."
        )
        sys.exit(1)

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(docs)
    print(f"Loaded {len(docs)} pages, split into {len(chunks)} chunks.")

    print(f"Loading embedding model '{EMBEDDING_MODEL}' (first run downloads it)...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    dimension = len(embeddings.embed_query("dimension probe"))

    pc = Pinecone(api_key=PINECONE_API_KEY)
    ensure_index(pc, PINECONE_INDEX_NAME, dimension)

    print(f"Embedding {len(chunks)} chunks and upserting into Pinecone...")
    PineconeVectorStore.from_documents(
        chunks,
        embedding=embeddings,
        index_name=PINECONE_INDEX_NAME,
        pinecone_api_key=PINECONE_API_KEY,
    )
    print("Ingestion complete.")


if __name__ == "__main__":
    main()
