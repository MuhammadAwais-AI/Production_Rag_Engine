import logging
import re
from typing import Any, Dict, List, Optional

from app.core.config import Settings, get_settings
from app.embedding.embeddings import EmbeddingGenerator
from app.generation.context_formatter import ContextFormatter
from app.generation.llm_client import LLMClient, LLMError
from app.generation.rag_chain import RAGChain
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.reranker import Reranker
from app.retrieval.retrieval_pipeline import RetrievalPipeline
from app.vector_db.vector_store import VectorStore

logger = logging.getLogger(__name__)

_UUID_UPLOAD_NAME_RE = re.compile(r"^[0-9a-f]{32}\.(pdf|docx)$", re.IGNORECASE)


class LLMNotConfiguredError(LLMError):
    """Raised when Gemini API key is missing and generation is requested."""


class UnconfiguredLLMClient:
    """Placeholder client allowing startup and ingestion without an API key."""

    is_configured = False

    def __init__(self, model: str = "gemini-2.5-flash"):
        self.model = model

    def generate(self, prompt: Dict[str, str]) -> str:
        raise LLMNotConfiguredError(
            "GEMINI_API_KEY is not configured. Set it in your environment to answer questions."
        )


def build_bm25_corpus(vector_store: VectorStore) -> List[Dict[str, Any]]:
    """
    Load stored chunks from ChromaDB and deduplicate identical content for BM25.

    Prefers original human-readable filenames over legacy UUID upload names
    when duplicate texts already exist in the collection.
    """
    unique_documents: Dict[str, Dict[str, Any]] = {}

    for doc in vector_store.get_all_documents():
        text = doc.get("text", "")
        text_key = " ".join(text.split()).strip()
        if not text_key:
            continue

        metadata = doc.get("metadata") or {}
        source = str(metadata.get("source", ""))

        if text_key not in unique_documents:
            unique_documents[text_key] = doc
        else:
            existing_source = str((unique_documents[text_key].get("metadata") or {}).get("source", ""))
            if _UUID_UPLOAD_NAME_RE.match(existing_source) and not _UUID_UPLOAD_NAME_RE.match(source):
                unique_documents[text_key] = doc

    return list(unique_documents.values())


def create_rag_chain(
    settings: Optional[Settings] = None,
    allow_empty_db: bool = False,
    allow_missing_llm: bool = False,
) -> RAGChain:
    """Construct and wire all RAG components from configuration."""
    cfg = settings or get_settings()

    vector_store = VectorStore(
        collection_name=cfg.chroma_collection_name,
        persist_directory=cfg.chroma_persist_dir,
    )

    total_chunks = vector_store.count()
    if total_chunks == 0 and not allow_empty_db:
        raise RuntimeError("Vector database is empty.")

    documents = build_bm25_corpus(vector_store)
    if not documents and not allow_empty_db:
        raise RuntimeError("No valid documents found.")

    logger.info(
        "VectorStore loaded: %d stored chunks, %d unique BM25 chunks.",
        total_chunks,
        len(documents),
    )

    embedding_generator = EmbeddingGenerator(
        model_name=cfg.embedding_model,
        device=cfg.embedding_device,
        batch_size=cfg.embedding_batch_size,
    )

    hybrid_retriever = HybridRetriever(
        documents=documents,
        vector_store=vector_store,
        embedding_generator=embedding_generator,
        rrf_k=cfg.rrf_k,
        allow_empty=allow_empty_db,
    )

    reranker = (
        Reranker(
            model_name=cfg.reranker_model,
            device=cfg.reranker_device,
        )
        if cfg.use_reranker
        else None
    )

    retrieval_pipeline = RetrievalPipeline(
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
    )

    try:
        llm_client: Any = LLMClient(
            model=cfg.gemini_model,
            timeout_seconds=cfg.llm_timeout_seconds,
            max_retries=cfg.llm_max_retries,
        )
        llm_client.is_configured = True
    except ValueError:
        if not allow_missing_llm:
            raise
        logger.warning("GEMINI_API_KEY is not set; starting with LLM generation disabled.")
        llm_client = UnconfiguredLLMClient(model=cfg.gemini_model)

    return RAGChain(
        retrieval_pipeline=retrieval_pipeline,
        prompt_builder=ContextFormatter(max_context_chars=cfg.max_context_chars),
        llm_client=llm_client,
    )
