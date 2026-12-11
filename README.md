# Production RAG Engine

A production-ready Retrieval-Augmented Generation (RAG) backend built with FastAPI, ChromaDB, Sentence Transformers, BM25, Reciprocal Rank Fusion (RRF), Cross-Encoder reranking, and the Google Gemini API.

---

## 1. Project Overview

Production RAG Engine lets users upload PDF and DOCX documents, extract and structure their contents into metadata-rich chunks, index them into a hybrid dense + sparse retrieval pipeline, and ask grounded natural-language questions answered with source citations.

## 2. Problem Statement

Naive RAG prototypes often fail in real document workflows because:
- **Table rows lose column headers**, causing queries about a specific row (such as an SLA target) to retrieve the table header instead of the matching row.
- **FAQ question-and-answer pairs are split into separate chunks**, so the question line ranks above the answer itself.
- **Dense embeddings alone miss exact keyword matches**, while keyword search alone misses paraphrases.
- **Duplicate file uploads and ungrounded prompts** pollute retrieval rankings and encourage LLM hallucinations.

Production RAG Engine solves these issues with structure-aware ingestion, hybrid RRF retrieval, Cross-Encoder reranking, strict grounding prompts, duplicate protection, and automated retrieval evaluation.

## 3. Key Features

- **Structure-Aware Ingestion**:
  - **PDF**: Page-by-page extraction via PyMuPDF with Unicode/whitespace normalization, hyphenation repair, encrypted/corrupt validation, and scanned/image-only detection.
  - **DOCX**: Reading-order traversal of paragraphs and tables via `python-docx`, section heading preservation, unified FAQ Q&A blocks, and column-header-bound table row chunks.
- **Configurable Chunking**: Word-window chunking with sentence-boundary awareness, configurable overlap, sequential `chunk_index` metadata, and atomic preservation of FAQ and table-row blocks.
- **Cached CPU-Ready Models**: Thread-safe caching for `all-MiniLM-L6-v2` embeddings and `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking.
- **Persistent Vector Store & Document Lifecycle**: ChromaDB storage with stable chunk IDs, SHA-256 content deduplication, document listing, inspection, deletion, and reindexing.
- **Two-Stage Hybrid Retrieval**: Vector similarity search + BM25 keyword retrieval fused with Reciprocal Rank Fusion (RRF), followed by Cross-Encoder reranking.
- **Grounded Generation & Citations**: Context-only Gemini prompts with prompt-injection defense, inline source citations, structured citation metadata, retry/backoff on rate limits, and timeout handling.
- **Production FastAPI Backend**: Input validation, MIME and magic-byte upload checks, file size limits, thread-safe index updates, and health checks.

## 4. Architecture

```mermaid
flowchart TD
    subgraph Ingestion Pipeline
        A[PDF / DOCX Upload] --> B[Extension, MIME & Signature Validation]
        B --> C[SHA-256 Duplicate Check]
        C --> D[PyMuPDF / python-docx Extraction]
        D --> E[Text Cleaning, FAQ Grouping & Table Header Binding]
        E --> F[Intelligent Chunking]
        F --> G[all-MiniLM-L6-v2 Embeddings]
        G --> H[(ChromaDB Persistent Store)]
        F --> I[(BM25 In-Memory Index)]
    end

    subgraph Query & Generation Pipeline
        Q[User Question] --> QE[Query Embedding]
        QE --> VS[ChromaDB Vector Search]
        Q --> BM[BM25 Keyword Search]
        VS --> RRF[Hybrid Fusion - RRF]
        BM --> RRF
        RRF --> CE[Cross-Encoder Reranker]
        CE --> CF[Citation-Aware Context Formatter]
        CF --> LLM[Google Gemini API]
        LLM --> ANS[Grounded Answer + Citations]
    end
```

## 5. Technology Stack

| Layer | Technology |
| --- | --- |
| API Framework | FastAPI, Uvicorn, Pydantic v2, pydantic-settings |
| Document Parsing | PyMuPDF (`pymupdf`), `python-docx` |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) |
| Sparse Retrieval | `rank-bm25` (`BM25Okapi`) |
| Vector Database | ChromaDB (`PersistentClient`, cosine space) |
| Reranking | Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) |
| LLM | Google Gemini API (`google-genai`, `gemini-2.5-flash`) |
| Testing | `pytest`, FastAPI `TestClient` |

## 6. Installation Instructions

```bash
# 1. Clone the repository and enter the project directory
cd production-rag-engine

# 2. Create and activate a virtual environment (Python 3.13)
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

## 7. Environment Setup

Copy `.env.example` to `.env` and add your own Gemini API key:

```bash
cp .env.example .env
```

Key environment variables (see `.env.example` for all options):

| Variable | Default | Description |
| --- | --- | --- |
| `GEMINI_API_KEY` | *(required for `/ask`)* | Google Gemini API key |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model identifier |
| `HOST` / `PORT` | `0.0.0.0` / `8000` | Uvicorn bind host and port |
| `MAX_FILE_SIZE_MB` | `20` | Maximum allowed upload size in MB |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `500` / `100` | Word-based chunk size and overlap |
| `CHROMA_PERSIST_DIR` | `data/chroma` | Persistent ChromaDB directory |
| `UPLOAD_DIR` | `data/raw/uploads` | Managed directory for uploaded files |

> Never commit `.env` or real API keys to version control.

## 8. How to Run Locally

### Option A: Index sample documents and start the API

```bash
# Index documents in data/raw/ (use --rebuild to back up existing data/chroma and rebuild)
python -m scripts.index_documents

# Start the FastAPI server
uvicorn app.api.main:app --host 0.0.0.0 --port 8000
```

Interactive API docs are available at `http://localhost:8000/docs`.

### Option B: Interactive CLI Q&A

```bash
python -m scripts.run_rag
```

### Option C: Run the test suite

```bash
python -m pytest -x -vv --tb=short
```

## 9. API Endpoint Documentation

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/health` | Returns service health and component readiness (VectorStore, embedding, reranker, LLM config) |
| `POST` | `/upload` | Validates and ingests a `.pdf` or `.docx` file (`replace=true` overwrites same-name files) |
| `POST` | `/ask` | Runs hybrid retrieval + reranking + Gemini generation and returns answer with citations |
| `GET` | `/documents` | Lists all indexed documents with chunk counts and metadata |
| `GET` | `/documents/{source}` | Returns chunk previews and metadata for a specific document |
| `POST` | `/documents/{source}/reindex` | Re-ingests and re-indexes an existing document from disk |
| `DELETE` | `/documents/{source}` | Deletes document chunks from ChromaDB, refreshes BM25, and removes managed upload files |

## 10. Example Document Upload

```bash
curl -X POST "http://localhost:8000/upload" \
  -F "file=@data/raw/sample.docx"
```

Example response (`201 Created`):

```json
{
  "message": "Document uploaded and indexed successfully.",
  "filename": "sample.docx",
  "doc_type": "docx",
  "file_hash": "e3b0c44298fc1c14...",
  "chunks_added": 14,
  "total_chunks": 14,
  "total_documents": 1
}
```

## 11. Example Question and Answer

```bash
curl -X POST "http://localhost:8000/ask" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is the initial response target for a high-priority support request?",
    "candidate_k": 20,
    "top_k": 5
  }'
```

Example response (`200 OK`):

```json
{
  "answer": "For a high-priority support request, the initial response target is within 4 business hours [Source: sample.docx, Section: 3. Support Team Service Targets, Chunk: 7].",
  "sources": ["sample.docx"],
  "citations": [
    {
      "source": "sample.docx",
      "page": null,
      "section": "3. Support Team Service Targets",
      "chunk_index": 7,
      "chunk_id": "chunk_7_sample.docx",
      "rerank_score": 8.4215,
      "rrf_score": 0.032787,
      "retrieval_sources": ["vector", "bm25"],
      "excerpt": "Section: 3. Support Team Service Targets\nRequest priority: High | Initial response target: Within 4 business hours | Example: A key feature is unavailable to a group of users."
    }
  ],
  "retrieval_info": {
    "candidate_k": 20,
    "top_k": 5,
    "retrieved_count": 5
  }
}
```

## 12. Evaluation Methodology and Actual Results

Retrieval quality is measured independently using `scripts/evaluate_retrieval.py` and `app/evaluation/metrics.py` (`Recall@5`, `MRR@5`, and `NDCG@5`).

### Baseline vs. Post-Improvement Results

- **Baseline** (9 queries on the original index with ungrouped FAQs, unmerged table headers, and duplicate uploads):
  - **Recall@5**: `1.0000`
  - **MRR@5**: `0.7778`
  - **NDCG@5**: `0.8325`
  - *Weaknesses*: FAQ Q7 ranked the answer at #2 behind the standalone `Q:` line; table queries Q8 and Q9 ranked the target rows at #4 behind the bare table header and section headings.

- **After Improvements** (14 queries on the rebuilt deduplicated index of `sample.docx` with unified FAQ blocks and header-bound table rows):
  - **Recall@5**: `1.0000`
  - **MRR@5**: `1.0000`
  - **NDCG@5**: `1.0000`
  - *All 14 queries* retrieved their ground-truth chunks at Rank 1 (and Rank 1–2 for the multi-chunk AI/ML/DL query).

Run the evaluation yourself:

```bash
python -m scripts.evaluate_retrieval
```

## 13. Project Structure

```text
production-rag-engine/
├── app/
│   ├── api/
│   │   ├── dependencies.py       # Component wiring & BM25 deduplication
│   │   ├── main.py               # FastAPI app & lifespan management
│   │   ├── routes.py             # /health, /ask, /upload, /documents endpoints
│   │   └── schemas.py            # Pydantic request/response models
│   ├── core/
│   │   ├── config.py             # Environment-based Settings (pydantic-settings)
│   │   └── logging.py            # Structured logging setup
│   ├── embedding/
│   │   └── embeddings.py         # Cached all-MiniLM-L6-v2 embedding generator
│   ├── evaluation/
│   │   └── metrics.py            # Recall@K, MRR@K, NDCG@K
│   ├── generation/
│   │   ├── context_formatter.py  # Grounded, citation-aware prompt formatter
│   │   ├── llm_client.py         # Gemini client with retries, timeouts & error mapping
│   │   ├── prompt_builder.py     # Legacy/simple prompt builder
│   │   └── rag_chain.py          # End-to-end RAG orchestration + citations
│   ├── ingestion/
│   │   ├── chunker.py            # Metadata-preserving & boundary-aware chunker
│   │   ├── docx_loader.py        # Reading-order DOCX, FAQ & table-row extractor
│   │   ├── pdf_loader.py         # PyMuPDF extractor with scanned/corrupt checks
│   │   ├── pipeline.py           # Unified file ingestion entrypoint
│   │   └── text_cleaner.py       # Unicode & whitespace normalization
│   ├── retrieval/
│   │   ├── bm25_retriever.py     # BM25Okapi retriever with small-corpus safeguard
│   │   ├── hybrid_retriever.py   # Vector + BM25 RRF fusion & deduplication
│   │   ├── pipeline_orchestrator.py # Backward-compatible re-export
│   │   ├── reranker.py           # Cached Cross-Encoder reranker
│   │   ├── retrieval_pipeline.py # Two-stage hybrid + rerank pipeline
│   │   └── retriever.py          # Dense-only ChromaDB retriever
│   └── vector_db/
│       └── vector_store.py       # Persistent ChromaDB wrapper & document CRUD
├── data/
│   ├── evaluation/               # Reference chunks and evaluation query sets
│   ├── processed/                # Evaluation queries (`queries.json`)
│   └── raw/                      # Source documents (`sample.docx`)
├── scripts/
│   ├── check_index.py            # Quick inspection of raw files & ChromaDB count
│   ├── evaluate_retrieval.py     # Retrieval evaluation report runner
│   ├── index_documents.py        # CLI indexer with `--rebuild` backup migration
│   └── run_rag.py                # Interactive CLI RAG session
├── tests/                        # Automated pytest test suite (79 tests)
├── Dockerfile
├── docker-compose.yml
├── main.py
├── requirements.txt
└── .env.example
```

## 14. Deployment Guide

### Running with Docker Compose (Local or Single VM)

```bash
docker compose up --build -d
```

Named Docker volumes (`rag_chroma_data`, `rag_uploads_data`) persist `data/chroma` and `data/raw/uploads` across container restarts.

### Low-Cost Cloud Hosting Options

Because this service loads two PyTorch transformer models (`all-MiniLM-L6-v2` and `cross-encoder/ms-marco-MiniLM-L-6-v2`) in memory and stores vectors locally in ChromaDB:

| Platform | Persistent Disk | RAM Considerations | Suitability |
| --- | --- | --- | --- |
| **Render (Starter / Standard)** | Requires attaching a Persistent Disk mounted to `/app/data` | Free tier (512 MB) is too small for PyTorch + SentenceTransformers; **2 GB RAM** plan recommended | Good low-cost PaaS with persistent disk |
| **Railway** | Supports persistent Volumes mounted at `/app/data` | Usage-based; allocate at least **2 GB RAM** | Easy Docker deployment with volume persistence |
| **Fly.io** | Built-in Fly Volumes for `/app/data` | Choose `shared-cpu-2x` / **2 GB RAM** machine | Good performance and low-cost persistent volume |
| **Small VPS (Hetzner / DigitalOcean)** | Native local SSD | 2–4 GB RAM droplet (~$5–12/mo) with `docker compose` | Best cost-to-RAM ratio with full persistence |

> Avoid ephemeral-only free-tier hosts without persistent disks, as container restarts will erase `data/chroma` and uploaded files.

## 15. Limitations & Future Improvements

### Current Limitations
- **No OCR for scanned PDFs**: Image-only PDFs are detected and rejected cleanly rather than OCR'd.
- **In-memory BM25 index**: BM25 is rebuilt from ChromaDB on startup and document mutations; suitable for small-to-medium corpora (thousands of chunks), not multi-million-chunk scale.
- **Single-process locking**: Concurrent upload synchronization uses an in-process `RLock`; running multiple Uvicorn workers (`--workers > 1`) would require an external shared index/queue.
- **Evaluation dataset size**: Current quantitative metrics are measured on a 14-query benchmark over `sample.docx`; expanding to multi-document PDF + DOCX benchmarks will strengthen coverage further.

### Future Improvements
- Add optional OCR fallback (e.g., Tesseract) for scanned PDFs.
- Add authentication (API key / JWT) and rate limiting middleware for multi-tenant deployments.
- Support streaming responses (`SSE`) on `/ask` and background async ingestion queues for very large PDFs.
- Expand evaluation to include end-to-end RAG answer faithfulness and multi-document PDF/DOCX test corpora.
