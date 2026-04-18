# Puls-Events RAG Chatbot — Proof of Concept

A proof-of-concept RAG (Retrieval-Augmented Generation) system that recommends cultural events in the Hauts-de-France region. Users can ask questions in natural language and receive relevant event suggestions sourced from the Open Agenda API.

---

## Objectives

- Demonstrate the feasibility of a RAG-based chatbot for cultural event discovery.
- Evaluate retrieval and generation quality using RAGAS metrics.
- Provide a reproducible pipeline: data collection → cleaning → indexing → chatbot.

---

## Architecture

```text
Open Agenda API
      ↓
fetch_events.py       # Collect raw events (JSONL)
      ↓
clean_events.py       # Clean and structure data (Parquet)
      ↓
index_events.py       # Chunk, embed and build FAISS index
      ↓
chatbot.py            # Streamlit chatbot (RAG pipeline)
```

**RAG pipeline (per user question):**

1. Extract structured filters from the question (city, date, event type) via Mistral LLM
2. Search FAISS index with semantic search + metadata filtering
3. Regroup retrieved chunks by event
4. Stream a natural language response via Mistral LLM

---

## Prerequisites

- Python 3.12
- [uv](https://github.com/astral-sh/uv) package manager
- A [Mistral AI](https://console.mistral.ai/) API key

---

## Installation

```bash
# Clone the repository
git clone https://github.com/VincentBoulard-DataEngineer/poc-rag-puls-events.git
cd poc_rag

# Create virtual environment and install dependencies
uv sync
```

Create a `.env` file at the project root:

```text
MISTRAL_API_KEY=your_api_key_here
HF_TOKEN=your_huggingface_token_here  # optional, suppresses HuggingFace warnings in logs
```

> **All commands must be run from the project root (`poc_rag/`).**

---

## Reproducing the pipeline

```bash
# 1. Fetch events from Open Agenda API
uv run python src/fetch_events.py

# 2. Clean and structure raw data
uv run python src/clean_events.py

# 3. Build FAISS vector index
uv run python src/index_events.py

# 4. Launch the chatbot
uv run streamlit run src/chatbot.py
```

> **Note:** The OpenDataSoft API has a pagination constraint of 10 000 results per query. When the volume exceeds this limit, `fetch_events.py` automatically splits the date range into smaller sub-queries.  
> **Note:** Step 3 generates embeddings via the Mistral API and may take several minutes (~13 000 events → ~21 000 chunks).  

---

## Running tests

```bash
# Verify environment setup
uv run pytest tests/test_setup.py -v -s

# Validate cleaned data (geographic scope, date range, data quality)
uv run pytest tests/test_data.py -v

# Validate FAISS index (non-empty, search, metadata)
uv run pytest tests/test_index.py -v
```

---

## RAGAS evaluation

```bash
# Run with default parameters
uv run python tests/test_ragas.py
 
# Run with custom parameters
uv run python tests/test_ragas.py --model mistral-large-latest --k 10 --max-context 10500
 
# Use mistral-small for the pipeline, mistral-large as RAGAS judge
uv run python tests/test_ragas.py --model mistral-small-latest --ragas-model mistral-large-latest
```
 
Available arguments:
 
| Argument | Default | Description |
| --- | --- | --- |
| `--model` | `mistral-large-latest` | LLM for filter extraction and generation |
| `--temperature` | `0.2` | Temperature for the generation LLM |
| `--k` | `5` | Number of FAISS results after metadata filtering |
| `--fetch-k` | `500` | Number of FAISS candidates explored before filtering |
| `--max-context` | `6000` | Maximum context length in characters |
| `--ragas-model` | `mistral-large-latest` | LLM used by RAGAS to score responses |
 
> **Note:** The Mistral free tier has strict rate limits. If you encounter 429 errors, wait a few minutes between runs.

---

## Project structure

```text
poc_rag/
├── src/
│   ├── fetch_events.py       # Fetch events from Open Agenda API via OpenDataSoft
│   ├── clean_events.py       # Clean raw data: dedup, HTML stripping, normalization, geographic filtering
│   ├── index_events.py       # Build FAISS vector index with Mistral embeddings
│   └── chatbot.py            # Streamlit chatbot with RAG pipeline
├── tests/
│   ├── test_setup.py         # Verify all required packages are installed
│   ├── test_data.py          # Validate cleaned Parquet data
│   ├── test_index.py         # Validate FAISS index integrity and search
│   └── test_ragas.py         # RAGAS evaluation on annotated Q&A dataset
├── data/
│   ├── raw/
│   │   └── events_raw.jsonl          # Raw events fetched from API (not versioned)
│   ├── processed/
│   │   └── events_cleaned.parquet    # Cleaned and structured events (not versioned)
│   ├── faiss_index/
│   │   ├── index.faiss               # FAISS vector index (not versioned)
│   │   └── index.pkl                 # Docstore: chunk text + metadata (not versioned)
│   └── logs/                         # Execution logs per script (not versioned)
├── .env                      # API key (not versioned)
├── .python-version           # Python version pin
├── pyproject.toml            # Project dependencies
├── uv.lock                   # Dependency lock file
└── README.md
```

---

## Key configuration

| Parameter | Value | Location |
| --- | --- | --- |
| Geographic scope | Hauts-de-France (fuzzy search) | `src/fetch_events.py` |
| Time range | Past 365 days + upcoming | `src/fetch_events.py` |
| Valid departments | Aisne, Nord, Oise, Pas-de-Calais, Somme | `src/clean_events.py` |
| Embedding model | `mistral-embed` (dim 1024) | `src/index_events.py` |
| Chunk size / overlap | 1000 / 200 characters | `src/index_events.py` |
| Chat model | `mistral-large-latest` | `src/chatbot.py` |
| FAISS search k | 5 | `src/chatbot.py` |
| Max context length | 6000 characters | `src/chatbot.py` |

> **Note:** The chat model, search k and context length were selected based on RAGAS evaluation across three configurations. `mistral-large-latest` with `k=5` and a 6000-character context produced the best results (faithfulness: 0.833, answer_relevancy: 0.646). Increasing k and context length beyond these values did not improve scores.

---

## Data source

Events are fetched from the [Open Agenda public dataset](https://public.opendatasoft.com/explore/dataset/evenements-publics-openagenda) via the OpenDataSoft API. No authentication required.

---

## Dependencies

Main packages: `langchain`, `langchain-community`, `langchain-mistralai`, `langchain-core`, `langchain-text-splitters`, `faiss-cpu`, `pandas`, `requests`, `python-dotenv`, `streamlit`, `beautifulsoup4`, `ragas`, `openai`, `tqdm`, `pytest`.
