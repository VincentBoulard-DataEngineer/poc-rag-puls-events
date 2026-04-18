"""
Build a FAISS vector index from cleaned event data.

Loads cleaned events from Parquet, splits them into chunks using RecursiveCharacterTextSplitter,
generates embeddings with Mistral AI, and builds a FAISS vector index for semantic search.
"""

import argparse
import sys
import logging
import os
from pathlib import Path
from uuid import uuid4

import faiss
import pandas as pd
from dotenv import load_dotenv
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_mistralai import MistralAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

INPUT_FILE = Path("data/processed/events_cleaned.parquet")
OUTPUT_DIR = Path("data/faiss_index")
LOG_DIR = Path("data/logs")

DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200

EMBEDDING_MODEL = "mistral-embed"

LOG_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(f"{LOG_DIR}/index_events.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)

COLUMNS_CONTENT = [
    ("title_fr", "Titre"),
    ("description_fr", "Description"),
    ("longdescription_fr", "Détails"),
    ("conditions_fr", "Conditions"),
    ("daterange_fr", "Date"),
    ("location_name", "Lieu"),
    ("location_address", "Adresse"),
    ("location_postalcode", "Code postal"),
    ("location_city", "Ville"),
    ("keywords_fr", "Mots-clés"),
    ("canonicalurl", "Lien"),
    ("registration", "Inscription"),
]

COLUMNS_METADATA = [
    "uid",
    "location_city",
    "location_department",
    "firstdate_begin",
    "lastdate_end",
    "status",
    "attendancemode",
    "latitude",
    "longitude",
]


def build_page_content(row):
    """
    Combine text fields into a single string for vectorization.

    Args:
        row (pd.Series): A row from the cleaned DataFrame.

    Returns:
        str: Combined text with labeled fields.
    """

    parts = []

    for col, label in COLUMNS_CONTENT:
        value = row.get(col)

        if col == "keywords_fr":
            if isinstance(value, list) and len(value) > 0:
                parts.append(f"{label} : {', '.join(str(k) for k in value)}")
            continue

        if pd.notna(value):
            parts.append(f"{label} : {value}")

    return "\n".join(parts)


def build_metadata(row):
    """
    Build metadata from a row.

    Args:
        row (pd.Series): A row from the cleaned DataFrame.

    Returns:
        dict: Metadata dictionary.
    """

    metadata = {}

    for col in COLUMNS_METADATA:
        value = row.get(col)
        if pd.notna(value):
            metadata[col] = value
        else:
            metadata[col] = None

    return metadata


def build_documents(df):
    """
    Build LangChain Documents from the cleaned DataFrame.

    Args:
        df (pd.DataFrame): Cleaned event data.

    Returns:
        list[Document]: List of LangChain Documents.
    """

    documents = []

    for _, row in df.iterrows():
        content = build_page_content(row)
        metadata = build_metadata(row)
        documents.append(Document(page_content=content, metadata=metadata))

    return documents


def chunk_documents(documents, chunk_size, chunk_overlap):
    """
    Split documents into chunks.

    Each chunk inherits the metadata of its parent document.

    Args:
        documents (list[Document]): List of LangChain Documents.

    Returns:
        list[Document]: List of chunked Documents.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size = chunk_size,
        chunk_overlap = chunk_overlap,
    )

    return splitter.split_documents(documents)


def main():
    """Build FAISS index from cleaned event data."""

    parser = argparse.ArgumentParser(description="Build FAISS index from cleaned event data")

    parser.add_argument(
        "--chunk-size",
        dest="chunk_size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Maximum number of characters per chunk (default: {DEFAULT_CHUNK_SIZE})",
    )
    parser.add_argument(
        "--chunk-overlap",
        dest="chunk_overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        help=f"Number of overlapping characters between consecutive chunks (default: {DEFAULT_CHUNK_OVERLAP})",
    )

    args = parser.parse_args()

    if not os.getenv("MISTRAL_API_KEY"):
        logger.error("MISTRAL_API_KEY not found in environment")
        sys.exit(1)

    logger.info("Loading cleaned data from %s", INPUT_FILE)
    df = pd.read_parquet(INPUT_FILE)
    logger.info("Loaded %d events", len(df))

    logger.info("Building documents")
    documents = build_documents(df)
    logger.info("Built %d documents", len(documents))

    logger.info("Chunking (chunk_size=%d, overlap=%d)", args.chunk_size, args.chunk_overlap)
    chunks = chunk_documents(documents, args.chunk_size, args.chunk_overlap)
    logger.info("Created %d chunks from %d documents", len(chunks), len(documents))

    logger.info("Initializing Mistral embeddings (model=%s)", EMBEDDING_MODEL)
    embeddings = MistralAIEmbeddings(model=EMBEDDING_MODEL)

    logger.info("Creating FAISS index")
    embedding_dim = len(embeddings.embed_query("hello world"))
    index = faiss.IndexFlatL2(embedding_dim)

    vector_store = FAISS(
        embedding_function=embeddings,
        index=index,
        docstore=InMemoryDocstore(),
        index_to_docstore_id={},
    )

    logger.info("Adding %d chunks to FAISS index (this may take a few minutes)", len(chunks))
    uuids = [str(uuid4()) for _ in chunks]
    vector_store.add_documents(documents=chunks, ids=uuids)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    vector_store.save_local(str(OUTPUT_DIR))
    logger.info("Saved FAISS index to %s", OUTPUT_DIR)

    logger.info(
        "Indexing complete: %d events -> %d chunks -> %d vectors (dim=%d)",
        len(df), len(chunks), vector_store.index.ntotal, embedding_dim,
    )


if __name__ == "__main__":
    main()
