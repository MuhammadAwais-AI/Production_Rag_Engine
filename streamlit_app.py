import os
import sys
from pathlib import Path

# Swap stdlib sqlite3 with pysqlite3-binary on Linux (e.g. Streamlit Community Cloud)
# before chromadb or any app.* module is imported.
try:
    __import__("pysqlite3")
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import streamlit as st

# Copy Streamlit secrets into os.environ before importing app.* so pydantic-settings
# and LLMClient pick them up automatically on Streamlit Community Cloud, while still
# falling back cleanly to local .env when secrets.toml is absent.
try:
    for _key, _value in st.secrets.items():
        if isinstance(_value, (str, int, float, bool)):
            env_key = str(_key)
            if not os.environ.get(env_key):
                os.environ[env_key] = str(_value)
except Exception:
    pass

st.set_page_config(
    page_title="Ask My Docs | Production RAG",
    page_icon="📚",
    layout="wide",
)

import hashlib
import logging
import re
import threading
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

import numpy as np

from app.api.dependencies import LLMNotConfiguredError, build_bm25_corpus, create_rag_chain
from app.core.config import Settings, get_settings
from app.core.logging import setup_logging
from app.embedding.embeddings import EmbeddingGenerator
from app.generation.llm_client import LLMError, LLMRateLimitError, LLMTimeoutError
from app.ingestion.pipeline import ingest_file
from app.vector_db.vector_store import VectorStore

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {".pdf", ".docx"}
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _sanitize_filename(raw_filename: str) -> str:
    base_name = Path(raw_filename).name.strip()
    cleaned = _SAFE_NAME_RE.sub("_", base_name).strip("._")
    if not cleaned or "." not in cleaned:
        raise ValueError("Invalid filename.")
    return cleaned


def _validate_file_signature(content: bytes, extension: str) -> bool:
    if extension == ".pdf":
        return content.lstrip()[:5] == b"%PDF-"
    if extension == ".docx":
        return content[:4] == b"PK\x03\x04"
    return False


def _refresh_bm25(hybrid_retriever: Any, vector_store: VectorStore) -> None:
    documents = build_bm25_corpus(vector_store)
    hybrid_retriever.update_documents(documents)


def _auto_index_raw_documents(cfg: Settings) -> int:
    """Index PDF and DOCX files from data/raw/ when ChromaDB is missing or empty."""
    raw_dir = REPO_ROOT / "data" / "raw"
    if not raw_dir.exists():
        logger.warning("Raw documents directory does not exist: %s", raw_dir)
        return 0

    uploads_dir = Path(cfg.upload_dir).resolve()
    files = [
        file
        for file in sorted(raw_dir.rglob("*"))
        if file.is_file()
        and file.suffix.lower() in ALLOWED_EXTENSIONS
        and uploads_dir not in file.resolve().parents
    ]
    if not files:
        logger.info("No PDF or DOCX documents found in %s.", raw_dir)
        return 0

    vector_store = VectorStore(
        collection_name=cfg.chroma_collection_name,
        persist_directory=cfg.chroma_persist_dir,
    )
    embedding_generator = EmbeddingGenerator(
        model_name=cfg.embedding_model,
        device=cfg.embedding_device,
        batch_size=cfg.embedding_batch_size,
    )

    seen_hashes: set[str] = set()
    total_added = 0

    for file in files:
        file_hash = hashlib.sha256(file.read_bytes()).hexdigest()
        if file_hash in seen_hashes:
            continue

        existing = vector_store.find_source_by_hash(file_hash)
        if existing:
            seen_hashes.add(file_hash)
            continue

        chunks = ingest_file(
            file_path=str(file),
            chunk_size=cfg.chunk_size,
            overlap=cfg.chunk_overlap,
            source_name=file.name,
        )
        if not chunks:
            logger.warning("No extractable text in %s; skipping.", file.name)
            continue

        for chunk in chunks:
            meta = dict(chunk.get("metadata") or {})
            meta["file_hash"] = file_hash
            chunk["metadata"] = meta

        texts = [chunk["text"] for chunk in chunks]
        embeddings = np.asarray(
            embedding_generator.generate_embeddings(texts),
            dtype=np.float32,
        )
        vector_store.replace_document(file.name, chunks, embeddings)
        seen_hashes.add(file_hash)
        total_added += len(chunks)
        logger.info("Auto-indexed %d chunks from %s.", len(chunks), file.name)

    return total_added


@st.cache_resource(show_spinner="Loading RAG models and vector database...")
def load_rag_engine() -> dict[str, Any]:
    """Build and cache all RAG components once per Streamlit server process."""
    cfg = get_settings()
    setup_logging(cfg.log_level)

    persist_dir = Path(cfg.chroma_persist_dir)
    if not persist_dir.exists() or not any(persist_dir.iterdir()):
        _auto_index_raw_documents(cfg)
    else:
        existing_store = VectorStore(
            collection_name=cfg.chroma_collection_name,
            persist_directory=cfg.chroma_persist_dir,
        )
        if existing_store.count() == 0:
            _auto_index_raw_documents(cfg)

    rag_chain = create_rag_chain(
        settings=cfg,
        allow_empty_db=True,
        allow_missing_llm=True,
    )
    return {
        "settings": cfg,
        "rag_chain": rag_chain,
        "index_lock": threading.RLock(),
    }


def _ingest_uploaded_file(
    uploaded_file: Any,
    cfg: Settings,
    rag_chain: Any,
    index_lock: threading.RLock,
    replace: bool = False,
) -> dict[str, Any]:
    """Validate, ingest, embed, and add an uploaded PDF/DOCX to ChromaDB and BM25."""
    if not getattr(uploaded_file, "name", None):
        raise ValueError("Filename is required.")

    safe_filename = _sanitize_filename(uploaded_file.name)
    extension = Path(safe_filename).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise ValueError("Only PDF and DOCX files are supported.")

    content = uploaded_file.getvalue()
    if not content:
        raise ValueError("Uploaded file is empty.")

    if len(content) > cfg.max_file_size_bytes:
        raise ValueError(f"File size cannot exceed {cfg.max_file_size_mb} MB.")

    if not _validate_file_signature(content, extension):
        raise ValueError(
            f"File content does not match a valid {extension.lstrip('.').upper()} file."
        )

    file_hash = hashlib.sha256(content).hexdigest()
    hybrid_retriever = rag_chain.retrieval_pipeline.hybrid_retriever
    vector_store: VectorStore = hybrid_retriever.vector_store
    embedding_generator: EmbeddingGenerator = hybrid_retriever.embedding_generator

    with index_lock:
        existing_by_hash = vector_store.find_source_by_hash(file_hash)
        if existing_by_hash:
            raise ValueError(
                f"Duplicate document: identical content is already indexed as '{existing_by_hash}'."
            )

        if vector_store.has_source(safe_filename) and not replace:
            raise ValueError(
                f"A document named '{safe_filename}' is already indexed. "
                "Check 'Replace existing document' to overwrite it."
            )

    upload_dir = Path(cfg.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    saved_path = upload_dir / f"{uuid4().hex}_{safe_filename}"
    saved_path.write_bytes(content)

    try:
        chunks = ingest_file(
            file_path=str(saved_path),
            chunk_size=cfg.chunk_size,
            overlap=cfg.chunk_overlap,
            source_name=safe_filename,
        )
        if not chunks:
            raise ValueError("No extractable text was found in the document.")

        uploaded_at = datetime.now(timezone.utc).isoformat()
        for chunk in chunks:
            metadata = dict(chunk.get("metadata") or {})
            metadata["source"] = safe_filename
            metadata["file_hash"] = file_hash
            metadata["stored_path"] = str(saved_path)
            metadata["uploaded_at"] = uploaded_at
            chunk["metadata"] = metadata

        texts = [chunk["text"] for chunk in chunks]
        embeddings = np.asarray(
            embedding_generator.generate_embeddings(texts),
            dtype=np.float32,
        )

        with index_lock:
            if replace and vector_store.has_source(safe_filename):
                old_chunks = vector_store.get_document_chunks(safe_filename)
                for old in old_chunks:
                    old_path_str = (old.get("metadata") or {}).get("stored_path")
                    if old_path_str and old_path_str != str(saved_path):
                        Path(old_path_str).unlink(missing_ok=True)
                vector_store.replace_document(safe_filename, chunks, embeddings)
            else:
                vector_store.add_documents(chunks, embeddings)

            _refresh_bm25(hybrid_retriever, vector_store)
            total_chunks = vector_store.count()
            total_documents = vector_store.document_count()

        return {
            "filename": safe_filename,
            "chunks_added": len(chunks),
            "total_chunks": total_chunks,
            "total_documents": total_documents,
        }
    except Exception:
        saved_path.unlink(missing_ok=True)
        raise


def _delete_document(
    source: str,
    cfg: Settings,
    rag_chain: Any,
    index_lock: threading.RLock,
) -> int:
    hybrid_retriever = rag_chain.retrieval_pipeline.hybrid_retriever
    vector_store: VectorStore = hybrid_retriever.vector_store
    upload_dir = Path(cfg.upload_dir).resolve()

    with index_lock:
        chunks = vector_store.get_document_chunks(source)
        if not chunks:
            return 0

        stored_paths = {
            (chunk.get("metadata") or {}).get("stored_path")
            for chunk in chunks
            if (chunk.get("metadata") or {}).get("stored_path")
        }
        deleted_count = vector_store.delete_by_source(source)
        _refresh_bm25(hybrid_retriever, vector_store)

    for path_str in stored_paths:
        candidate = Path(path_str).resolve()
        if upload_dir in candidate.parents:
            candidate.unlink(missing_ok=True)

    return deleted_count


def _render_citations(citations: list[dict[str, Any]], retrieval_info: dict[str, Any] | None = None) -> None:
    if not citations:
        return

    with st.expander(f"📖 Sources & Citations ({len(citations)})"):
        for idx, citation in enumerate(citations, start=1):
            source = citation.get("source", "Unknown")
            details = []
            if citation.get("page") is not None:
                details.append(f"Page {citation['page']}")
            if citation.get("section"):
                details.append(f"Section: {citation['section']}")
            if citation.get("chunk_index") is not None:
                details.append(f"Chunk {citation['chunk_index']}")
            if citation.get("rerank_score") is not None:
                details.append(f"Rerank: {citation['rerank_score']:.4f}")
            elif citation.get("rrf_score") is not None:
                details.append(f"RRF: {citation['rrf_score']:.4f}")

            header = f"**{idx}. {source}**"
            if details:
                header += f" — {' | '.join(details)}"
            st.markdown(header)

            excerpt = citation.get("excerpt")
            if excerpt:
                st.caption(excerpt)

            if idx < len(citations):
                st.divider()

        if retrieval_info:
            st.caption(
                f"Retrieved {retrieval_info.get('retrieved_count', 0)} passages "
                f"(candidate_k={retrieval_info.get('candidate_k')}, top_k={retrieval_info.get('top_k')})"
            )


def main() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    try:
        engine = load_rag_engine()
    except Exception as error:
        logger.exception("Failed to initialize RAG engine")
        st.error(
            "Unable to start the RAG engine. Please verify your configuration and try again.\n\n"
            f"Details: {error}"
        )
        st.stop()

    cfg: Settings = engine["settings"]
    rag_chain = engine["rag_chain"]
    index_lock: threading.RLock = engine["index_lock"]
    hybrid_retriever = rag_chain.retrieval_pipeline.hybrid_retriever
    vector_store: VectorStore = hybrid_retriever.vector_store

    # -----------------------------
    # SIDEBAR
    # -----------------------------
    with st.sidebar:
        st.header("📁 Knowledge Base")

        documents = vector_store.list_documents()
        col1, col2 = st.columns(2)
        col1.metric("Documents", len(documents))
        col2.metric("Chunks", vector_store.count())

        reranker_status = "Enabled" if cfg.use_reranker else "Disabled (low-RAM mode)"
        llm_status = "Ready" if getattr(rag_chain.llm_client, "is_configured", True) else "Missing API key"
        st.caption(f"LLM: {llm_status} | Reranker: {reranker_status}")

        st.divider()
        st.subheader("Upload Document")
        uploaded_file = st.file_uploader(
            "Upload PDF or DOCX",
            type=["pdf", "docx"],
            help=f"Maximum file size: {cfg.max_file_size_mb} MB",
        )
        replace_existing = st.checkbox("Replace if filename already exists", value=False)

        if st.button("Upload & Index", use_container_width=True):
            if uploaded_file is None:
                st.warning("Please select a PDF or DOCX file first.")
            else:
                with st.spinner(f"Indexing '{uploaded_file.name}'..."):
                    try:
                        summary = _ingest_uploaded_file(
                            uploaded_file=uploaded_file,
                            cfg=cfg,
                            rag_chain=rag_chain,
                            index_lock=index_lock,
                            replace=replace_existing,
                        )
                        st.success(
                            f"Indexed **{summary['filename']}** "
                            f"({summary['chunks_added']} chunks)."
                        )
                        st.rerun()
                    except ValueError as error:
                        st.warning(str(error))
                    except RuntimeError as error:
                        st.error(f"Could not parse document: {error}")
                    except Exception:
                        logger.exception("Document upload failed")
                        st.error("An unexpected error occurred while indexing the document.")

        st.info(
            "Note: Uploaded files are temporary on Streamlit Community Cloud and are lost "
            "when the app restarts or sleeps. Base documents in `data/raw/` are auto-indexed on startup."
        )

        st.divider()
        st.subheader("Indexed Documents")
        if documents:
            for doc in documents:
                source = doc["source"]
                doc_col, btn_col = st.columns([4, 1])
                doc_col.markdown(f"📄 **{source}** ({doc['chunk_count']} chunks)")
                if btn_col.button("🗑️", key=f"delete_{source}", help=f"Remove {source}"):
                    with st.spinner(f"Removing '{source}'..."):
                        try:
                            _delete_document(source, cfg, rag_chain, index_lock)
                            st.rerun()
                        except Exception:
                            logger.exception("Failed to delete document '%s'", source)
                            st.error(f"Could not remove '{source}'.")
        else:
            st.caption("No documents indexed yet.")

        st.divider()
        if st.button("Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    # -----------------------------
    # MAIN CHAT INTERFACE
    # -----------------------------
    st.title("📚 Ask My Docs")
    st.caption("Production RAG Engine | Hybrid BM25 + Vector Retrieval with Google Gemini")

    if not getattr(rag_chain.llm_client, "is_configured", True):
        st.warning(
            "`GEMINI_API_KEY` is not configured. Add it to your local `.env` file or "
            "Streamlit Cloud Secrets (`Settings → Secrets`) to enable question answering."
        )

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            _render_citations(
                message.get("citations", []),
                message.get("retrieval_info"),
            )

    query = st.chat_input("Ask a question about your documents...")

    if query:
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            if vector_store.count() == 0:
                warning_msg = "No documents are indexed yet. Upload a PDF or DOCX in the sidebar to get started."
                st.warning(warning_msg)
                st.session_state.messages.append({"role": "assistant", "content": warning_msg})
                return

            with st.spinner("Searching documents and generating answer..."):
                try:
                    result = rag_chain.run(
                        query=query,
                        candidate_k=cfg.default_candidate_k,
                        top_k=cfg.default_top_k,
                    )
                except LLMNotConfiguredError:
                    st.error(
                        "Gemini API key is missing. Configure `GEMINI_API_KEY` in `.env` or "
                        "Streamlit Secrets and restart the app."
                    )
                    return
                except LLMRateLimitError:
                    st.warning("Gemini API rate limit reached. Please wait a moment and try again.")
                    return
                except LLMTimeoutError:
                    st.warning("The Gemini API request timed out. Please try again.")
                    return
                except LLMError as error:
                    st.error(f"The LLM service could not complete your request: {error}")
                    return
                except ValueError as error:
                    st.warning(str(error))
                    return
                except Exception:
                    logger.exception("Question answering failed")
                    st.error("Something went wrong while answering your question. Please try again.")
                    return

            answer = result.get("answer", "No answer returned.")
            citations = result.get("citations", [])
            retrieval_info = result.get("retrieval_info")

            st.markdown(answer)
            _render_citations(citations, retrieval_info)

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "citations": citations,
                "retrieval_info": retrieval_info,
            })


if __name__ == "__main__":
    main()
