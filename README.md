# 📚 Production RAG Engine

A production-style Retrieval-Augmented Generation (RAG) system that answers questions from your own PDF and DOCX documents, with citations. It combines **hybrid retrieval (BM25 + vector search)**, **cross-encoder reranking**, and **Google Gemini** for grounded answers.

🔗 **Live demo:** [awais-rag-engine1.streamlit.app](https://awais-rag-engine1.streamlit.app/)

---

## ✨ Features

- **Hybrid retrieval:** dense vector search (ChromaDB) fused with BM25Okapi using Reciprocal Rank Fusion (RRF), plus deduplication.
- **Two-stage pipeline:** hybrid retrieval followed by cross-encoder reranking (`ms-marco-MiniLM-L-6-v2`).
- **Grounded answers with citations:** every claim points back to its source file and section.
- **Document ingestion:** PDF (PyMuPDF, with scanned/corrupt checks) and DOCX (reading order, FAQ and table-row extraction).
- **Boundary-aware chunking** that preserves metadata.
- **Resilient LLM client:** Gemini with retries, timeouts, and error mapping.
- **Evaluation tooling:** Recall@K, MRR@K, and NDCG@K for measuring retrieval quality.
- **Streamlit chat UI:** ask questions, upload documents, manage the index, and view sources.
- **Tested:** automated pytest suite (80 tests).

---

## 🏗️ Architecture

```
            ┌──────────────┐
 Documents →│  Ingestion   │ load → clean → chunk
 (PDF/DOCX) └──────┬───────┘
                   ▼
            ┌──────────────┐
            │  Embeddings  │ all-MiniLM-L6-v2
            └──────┬───────┘
                   ▼
            ┌──────────────┐
            │   ChromaDB   │ persistent vector store
            └──────┬───────┘
                   │
 Question ─►┌──────▼───────┐   ┌──────────┐
            │ Hybrid Search│◄──│  BM25    │
            │ (RRF fusion) │   └──────────┘
            └──────┬───────┘
                   ▼
            ┌──────────────┐
            │  Reranker    │ cross-encoder (optional)
            └──────┬───────┘
                   ▼
            ┌──────────────┐
            │ Gemini + RAG │ citation-aware prompt
            └──────┬───────┘
                   ▼
              Answer + Sources
```

---

## 🧰 Tech Stack

| Layer | Technology |
|-------|------------|
| UI | Streamlit |
| LLM | Google Gemini |
| Embeddings | `all-MiniLM-L6-v2` (sentence-transformers) |
| Vector DB | ChromaDB (persistent) |
| Keyword search | BM25Okapi |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Parsing | PyMuPDF, python-docx |
| Config | pydantic-settings |
| Testing | pytest |

---

## 📁 Project Structure

```
Production_Rag_Engine/
├── streamlit_app.py          # Streamlit UI (deployment entrypoint)
├── app/
│   ├── api/                  # FastAPI layer (optional, not used by Streamlit)
│   ├── core/                 # Settings and logging
│   ├── embedding/            # Cached embedding generator
│   ├── evaluation/           # Recall@K, MRR@K, NDCG@K
│   ├── generation/           # Gemini client, prompt/context formatting, RAG chain
│   ├── ingestion/            # PDF/DOCX loaders, cleaner, chunker, pipeline
│   ├── retrieval/            # BM25, hybrid, reranker, retrieval pipeline
│   └── vector_db/            # ChromaDB wrapper and document CRUD
├── data/
│   ├── raw/                  # Source documents (auto-indexed on startup)
│   ├── chroma/               # Persisted vector index
│   └── evaluation/           # Evaluation query sets
├── scripts/                  # CLI tools (index, evaluate, run, inspect)
├── tests/                    # pytest suite
├── .streamlit/
│   └── secrets.toml.example  # Template for Streamlit secrets
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

---

## 🚀 Run Locally

**1. Clone and install**

```bash
git clone https://github.com/MuhammadAwais-AI/Production_Rag_Engine.git
cd Production_Rag_Engine
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**2. Add your Gemini API key**

Copy `.env.example` to `.env` and fill it in:

```env
GEMINI_API_KEY=your-key-here
USE_RERANKER=true
```

Get a free key at [aistudio.google.com](https://aistudio.google.com).

**3. Start the app**

```bash
streamlit run streamlit_app.py
```

On first launch, documents in `data/raw/` are indexed automatically if the vector store is empty.

---

## 📄 Adding Your Documents

- **Permanent:** put PDF/DOCX files in `data/raw/`, then commit and push. They are indexed on startup.
- **Temporary:** use the sidebar uploader in the app. On Streamlit Community Cloud, uploaded files are lost when the app restarts or sleeps.
- **CLI indexing:**

```bash
python scripts/index_documents.py            # index data/raw/
python scripts/index_documents.py --rebuild  # rebuild the index from scratch
```

> ⚠️ If your repository is public, do not commit private documents.

---

## ☁️ Deploy to Streamlit Community Cloud

1. Push this repo to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) → **Create app**.
3. Set:
   - **Repository:** your fork or repo
   - **Branch:** `main`
   - **Main file path:** `streamlit_app.py`
4. Under **Advanced settings**, choose **Python 3.13** and paste your secrets:

```toml
GEMINI_API_KEY = "your-real-key"
USE_RERANKER = "false"
```

5. Click **Deploy**.

**Memory tip:** Community Cloud has about 1 GB of RAM. If the app crashes with a resource-limit error, set `USE_RERANKER = "false"` in Secrets and reboot. Retrieval still works with hybrid search alone.

---

## ⚙️ Configuration

| Variable | Description | Default |
|----------|-------------|---------|
| `GEMINI_API_KEY` | Google Gemini API key (required) | none |
| `USE_RERANKER` | Enable the cross-encoder reranker | `true` |

See `.env.example` and `.streamlit/secrets.toml.example` for the full list.

---

## 🧪 Testing and Evaluation

```bash
pytest tests/ -v                          # run the test suite
python scripts/evaluate_retrieval.py      # Recall@K, MRR@K, NDCG@K report
python scripts/check_index.py             # inspect raw files and index count
python scripts/run_rag.py                 # interactive CLI session
```

---

## 🔌 Optional: FastAPI Backend

The original REST API is still in `app/api/` with `/health`, `/ask`, `/upload`, and `/documents` endpoints. The Streamlit app does not use it, but you can run it separately (install `fastapi` and `uvicorn` first):

```bash
uvicorn app.api.main:app --reload
```

A `Dockerfile` and `docker-compose.yml` are included for containerized deployment.

---

## ⚠️ Limitations

- Uploaded files on Streamlit Community Cloud are not persistent.
- Free hosting has limited RAM, and apps sleep when idle (the first request after sleep can be slow).
- Answers come only from the indexed documents; questions outside them may get "not found" style replies.
- Public deployments share your Gemini API quota, so monitor usage.

---

## 👤 Author

**Muhammad Awais**
GitHub: [@MuhammadAwais-AI](https://github.com/MuhammadAwais-AI)

---

