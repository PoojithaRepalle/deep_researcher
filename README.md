# Deep Researcher Agent

A Python-based research assistant that can search, analyze, and synthesize information from local text files. The system uses local embeddings and FAISS for retrieval and a language model for answer generation.

---

## Features

- Ingest local text files into chunks
- Build FAISS vector index for fast retrieval
- Retrieve relevant chunks based on user queries
- Generate answers using retrieved evidence (with source citations)
- Export research results in Markdown or PDF
- FastAPI backend for API access

---

## Working Flow

The Deep Researcher Agent follows a **step-by-step process**:

1. **Data Ingestion** – Reads `.txt` files and splits them into ~200-word chunks.
2. **Embedding Generation** – Converts chunks into embeddings using `all-MiniLM-L6-v2`.
3. **Indexing with FAISS** – Stores embeddings in a FAISS index for fast retrieval.
4. **Query Handling** – Retrieves top-k relevant chunks based on query embedding.
5. **Answer Generation** – Uses `distilgpt2` to synthesize an answer with sources.
6. **Report Export** – Generates Markdown or PDF reports with evidence and answer.
7. **API Access** – FastAPI backend allows external apps to query the agent.
