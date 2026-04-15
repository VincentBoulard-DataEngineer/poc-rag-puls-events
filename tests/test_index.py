"""
Tests for FAISS vector index and similarity search functionality.
"""

from pathlib import Path
import pytest
from langchain_community.vectorstores import FAISS
from langchain_mistralai import MistralAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

FAISS_INDEX_PATH = Path("data/faiss_index")

@pytest.fixture(scope="session")
def vector_store():
    """
    Load FAISS vector store.
    """

    if not FAISS_INDEX_PATH.exists():
        pytest.skip("FAISS index not found. Run index_events.py first.")

    embeddings = MistralAIEmbeddings(model="mistral-embed")

    return FAISS.load_local(
        str(FAISS_INDEX_PATH), 
        embeddings, 
        allow_dangerous_deserialization=True
    )

def test_index_exists(vector_store): # pylint: disable=redefined-outer-name
    """
    Verify FAISS index is not empty.
    """

    assert vector_store.index.ntotal > 0

def test_similarity_search_returns_results(vector_store): # pylint: disable=redefined-outer-name
    """
    Verify search returns results.
    """

    results = vector_store.similarity_search("théâtre lille", k=5)
    assert len(results) > 0

def test_search_results_have_metadata(vector_store): # pylint: disable=redefined-outer-name
    """
    Verify search results contain all required metadata fields.
    """

    results = vector_store.similarity_search("théâtre", k=3)

    required_fields = [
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

    for i, doc in enumerate(results):
        assert hasattr(doc, "metadata"), f"Result {i} missing metadata"

        for field in required_fields:
            assert field in doc.metadata, f"Result {i} missing '{field}' in metadata"

def test_search_results_have_page_content(vector_store): # pylint: disable=redefined-outer-name
    """
    Verify each search result contains non-empty page_content.
    """

    results = vector_store.similarity_search("musée", k=3)

    for i, doc in enumerate(results):
        assert len(doc.page_content) > 0, f"Result {i} has empty page_content"
        assert len(doc.page_content) > 50, f"Result {i} page_content suspiciously short"
