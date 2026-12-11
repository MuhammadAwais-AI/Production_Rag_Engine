import asyncio
import hashlib
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile

from app.api.dependencies import LLMNotConfiguredError, build_bm25_corpus
from app.api.schemas import (
    AskRequest,
    AskResponse,
    ChunkPreview,
    CitationItem,
    DeleteDocumentResponse,
    DocumentDetailResponse,
    DocumentListResponse,
    DocumentSummary,
    HealthResponse,
    ReindexDocumentResponse,
    RetrievalInfo,
    UploadResponse,
)
from app.core.config import Settings, get_settings
from app.generation.llm_client import LLMError, LLMRateLimitError, LLMTimeoutError
from app.ingestion.pipeline import ingest_file

logger = logging.getLogger(__name__)

router = APIRouter()

ALLOWED_EXTENSIONS = {".pdf", ".docx"}
ALLOWED_MIME_TYPES = {
    ".pdf": {"application/pdf", "application/x-pdf", "application/octet-stream"},
    ".docx": {
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/zip",
        "application/octet-stream",
    },
}
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _sanitize_filename(raw_filename: str) -> str:
    base_name = Path(raw_filename).name.strip()
    cleaned = _SAFE_NAME_RE.sub("_", base_name).strip("._")
    if not cleaned or "." not in cleaned:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    return cleaned


def _validate_file_signature(content: bytes, extension: str) -> bool:
    if extension == ".pdf":
        return content.lstrip()[:5] == b"%PDF-"
    if extension == ".docx":
        return content[:4] == b"PK\x03\x04"
    return False


def _get_settings(request: Request) -> Settings:
    return getattr(request.app.state, "settings", None) or get_settings()


def _refresh_bm25(hybrid_retriever, vector_store) -> None:
    documents = build_bm25_corpus(vector_store)
    hybrid_retriever.update_documents(documents)


# ==========================================
# 1. HEALTH CHECK
# ==========================================

@router.get("/health", response_model=HealthResponse)
async def health_check(request: Request):
    settings = _get_settings(request)
    rag_chain = getattr(request.app.state, "rag_chain", None)

    if rag_chain is None:
        return HealthResponse(
            status="initializing",
            service=settings.app_name,
            version=settings.app_version,
            components={"rag_chain": "not_initialized"},
        )

    hybrid_retriever = rag_chain.retrieval_pipeline.hybrid_retriever
    vector_store = hybrid_retriever.vector_store
    embedding_generator = hybrid_retriever.embedding_generator
    reranker = rag_chain.retrieval_pipeline.reranker
    llm_client = rag_chain.llm_client

    return HealthResponse(
        status="healthy",
        service=settings.app_name,
        version=settings.app_version,
        components={
            "vector_store": {
                "status": "ready",
                "collection": vector_store.collection_name,
                "total_chunks": vector_store.count(),
                "total_documents": vector_store.document_count(),
            },
            "embedding": {
                "model": embedding_generator.model_name,
                "device": embedding_generator.device,
            },
            "reranker": {
                "model": getattr(reranker, "model_name", settings.reranker_model),
                "device": getattr(reranker, "device", settings.reranker_device),
            },
            "llm": {
                "model": getattr(llm_client, "model", settings.gemini_model),
                "configured": getattr(llm_client, "is_configured", True),
            },
        },
    )


# ==========================================
# 2. ASK QUESTION
# ==========================================

@router.post("/ask", response_model=AskResponse)
async def ask_question(request: Request, payload: AskRequest):
    if payload.top_k > payload.candidate_k:
        raise HTTPException(
            status_code=422,
            detail="top_k cannot be greater than candidate_k.",
        )

    rag_chain = getattr(request.app.state, "rag_chain", None)
    if rag_chain is None:
        raise HTTPException(status_code=503, detail="RAG engine is not initialized.")

    try:
        result = await asyncio.to_thread(
            rag_chain.run,
            query=payload.query,
            candidate_k=payload.candidate_k,
            top_k=payload.top_k,
        )

        citations = [
            CitationItem(**citation)
            for citation in result.get("citations", [])
        ]
        info_data = result.get("retrieval_info")
        retrieval_info = RetrievalInfo(**info_data) if info_data else None

        return AskResponse(
            answer=result["answer"],
            sources=result["sources"],
            citations=citations,
            retrieval_info=retrieval_info,
        )

    except HTTPException:
        raise
    except LLMNotConfiguredError as error:
        raise HTTPException(status_code=503, detail=str(error))
    except LLMRateLimitError as error:
        raise HTTPException(status_code=429, detail=str(error))
    except LLMTimeoutError as error:
        raise HTTPException(status_code=504, detail=str(error))
    except LLMError:
        raise HTTPException(status_code=502, detail="Upstream LLM service failed.")
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))
    except Exception:
        logger.exception("Question answering failed")
        raise HTTPException(status_code=500, detail="Failed to process your question.")


# ==========================================
# 3. UPLOAD DOCUMENT
# ==========================================

@router.post("/upload", response_model=UploadResponse, status_code=201)
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    replace: bool = Query(
        default=False,
        description="Replace existing document if a file with the same name already exists.",
    ),
):
    settings = _get_settings(request)
    rag_chain = getattr(request.app.state, "rag_chain", None)
    if rag_chain is None:
        raise HTTPException(status_code=503, detail="RAG engine is not initialized.")

    saved_path: Path | None = None

    try:
        if not file.filename:
            raise HTTPException(status_code=400, detail="Filename is required.")

        safe_filename = _sanitize_filename(file.filename)
        extension = Path(safe_filename).suffix.lower()

        if extension not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail="Only PDF and DOCX files are supported.",
            )

        if file.content_type:
            mime = file.content_type.split(";")[0].strip().lower()
            if mime not in ALLOWED_MIME_TYPES[extension]:
                raise HTTPException(
                    status_code=415,
                    detail=f"Unsupported MIME type '{mime}' for {extension} file.",
                )

        max_bytes = settings.max_file_size_bytes
        content = await file.read(max_bytes + 1)

        if not content:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        if len(content) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File size cannot exceed {settings.max_file_size_mb} MB.",
            )

        if not _validate_file_signature(content, extension):
            raise HTTPException(
                status_code=400,
                detail=f"File content does not match a valid {extension.lstrip('.').upper()} file.",
            )

        file_hash = hashlib.sha256(content).hexdigest()

        retrieval_pipeline = rag_chain.retrieval_pipeline
        hybrid_retriever = retrieval_pipeline.hybrid_retriever
        vector_store = hybrid_retriever.vector_store
        embedding_generator = hybrid_retriever.embedding_generator
        index_lock = request.app.state.index_lock

        # Check duplicates before writing/ingesting
        with index_lock:
            existing_by_hash = vector_store.find_source_by_hash(file_hash)
            if existing_by_hash:
                raise HTTPException(
                    status_code=409,
                    detail=f"Duplicate document: identical content is already indexed as '{existing_by_hash}'.",
                )

            if vector_store.has_source(safe_filename) and not replace:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"A document named '{safe_filename}' is already indexed. "
                        "Pass replace=true to overwrite it."
                    ),
                )

        upload_dir = Path(settings.upload_dir)
        upload_dir.mkdir(parents=True, exist_ok=True)
        saved_path = upload_dir / f"{uuid4().hex}_{safe_filename}"
        saved_path.write_bytes(content)

        try:
            chunks = await asyncio.to_thread(
                ingest_file,
                str(saved_path),
                settings.chunk_size,
                settings.chunk_overlap,
                safe_filename,
            )
        except ValueError as error:
            saved_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=str(error))
        except RuntimeError:
            saved_path.unlink(missing_ok=True)
            raise HTTPException(
                status_code=400,
                detail="Uploaded file appears corrupted and could not be parsed.",
            )

        if not chunks:
            saved_path.unlink(missing_ok=True)
            raise HTTPException(
                status_code=400,
                detail="No extractable text was found in the document.",
            )

        uploaded_at = datetime.now(timezone.utc).isoformat()
        for chunk in chunks:
            metadata = dict(chunk.get("metadata") or {})
            metadata["source"] = safe_filename
            metadata["file_hash"] = file_hash
            metadata["stored_path"] = str(saved_path)
            metadata["uploaded_at"] = uploaded_at
            chunk["metadata"] = metadata

        texts = [chunk["text"] for chunk in chunks]
        embeddings = await asyncio.to_thread(
            embedding_generator.generate_embeddings,
            texts,
        )
        embeddings_arr = np.asarray(embeddings, dtype=np.float32)

        with index_lock:
            if replace and vector_store.has_source(safe_filename):
                old_chunks = vector_store.get_document_chunks(safe_filename)
                for old in old_chunks:
                    old_path_str = (old.get("metadata") or {}).get("stored_path")
                    if old_path_str and old_path_str != str(saved_path):
                        Path(old_path_str).unlink(missing_ok=True)
                vector_store.replace_document(safe_filename, chunks, embeddings_arr)
            else:
                vector_store.add_documents(chunks, embeddings_arr)

            _refresh_bm25(hybrid_retriever, vector_store)
            total_chunks = vector_store.count()
            total_documents = vector_store.document_count()

        logger.info(
            "Document indexed successfully: %s (%d chunks)",
            safe_filename,
            len(chunks),
        )

        return UploadResponse(
            message="Document uploaded and indexed successfully.",
            filename=safe_filename,
            doc_type=extension.lstrip("."),
            file_hash=file_hash,
            chunks_added=len(chunks),
            total_chunks=total_chunks,
            total_documents=total_documents,
        )

    except HTTPException:
        raise
    except Exception:
        if saved_path is not None:
            saved_path.unlink(missing_ok=True)
        logger.exception("Document upload failed")
        raise HTTPException(status_code=500, detail="Document processing failed.")
    finally:
        await file.close()


# ==========================================
# 4. DOCUMENT MANAGEMENT ENDPOINTS
# ==========================================

@router.get("/documents", response_model=DocumentListResponse)
async def list_documents(request: Request):
    rag_chain = getattr(request.app.state, "rag_chain", None)
    if rag_chain is None:
        raise HTTPException(status_code=503, detail="RAG engine is not initialized.")

    vector_store = rag_chain.retrieval_pipeline.hybrid_retriever.vector_store
    docs = vector_store.list_documents()

    return DocumentListResponse(
        total_documents=len(docs),
        total_chunks=vector_store.count(),
        documents=[
            DocumentSummary(
                source=doc["source"],
                doc_type=doc["doc_type"],
                chunk_count=doc["chunk_count"],
                file_hash=doc.get("file_hash"),
                uploaded_at=doc.get("uploaded_at"),
            )
            for doc in docs
        ],
    )


@router.get("/documents/{source}", response_model=DocumentDetailResponse)
async def get_document_details(request: Request, source: str):
    rag_chain = getattr(request.app.state, "rag_chain", None)
    if rag_chain is None:
        raise HTTPException(status_code=503, detail="RAG engine is not initialized.")

    vector_store = rag_chain.retrieval_pipeline.hybrid_retriever.vector_store
    chunks = vector_store.get_document_chunks(source)

    if not chunks:
        raise HTTPException(status_code=404, detail=f"Document '{source}' not found.")

    first_meta = chunks[0].get("metadata") or {}
    previews = []
    for chunk in chunks:
        meta = chunk.get("metadata") or {}
        chunk_idx = meta.get("chunk_index")
        page = meta.get("page")
        previews.append(
            ChunkPreview(
                chunk_id=chunk["chunk_id"],
                chunk_index=int(chunk_idx) if str(chunk_idx).isdigit() else None,
                block_type=meta.get("block_type"),
                page=int(page) if str(page).isdigit() else None,
                section=meta.get("section"),
                text=chunk["text"],
            )
        )

    return DocumentDetailResponse(
        source=source,
        doc_type=first_meta.get("doc_type", "unknown"),
        chunk_count=len(chunks),
        file_hash=first_meta.get("file_hash"),
        uploaded_at=first_meta.get("uploaded_at"),
        chunks=previews,
    )


@router.delete("/documents/{source}", response_model=DeleteDocumentResponse)
async def delete_document(request: Request, source: str):
    settings = _get_settings(request)
    rag_chain = getattr(request.app.state, "rag_chain", None)
    if rag_chain is None:
        raise HTTPException(status_code=503, detail="RAG engine is not initialized.")

    hybrid_retriever = rag_chain.retrieval_pipeline.hybrid_retriever
    vector_store = hybrid_retriever.vector_store
    index_lock = request.app.state.index_lock
    upload_dir = Path(settings.upload_dir).resolve()

    with index_lock:
        chunks = vector_store.get_document_chunks(source)
        if not chunks:
            raise HTTPException(status_code=404, detail=f"Document '{source}' not found.")

        stored_paths = {
            (chunk.get("metadata") or {}).get("stored_path")
            for chunk in chunks
            if (chunk.get("metadata") or {}).get("stored_path")
        }

        deleted_count = vector_store.delete_by_source(source)
        _refresh_bm25(hybrid_retriever, vector_store)
        total_chunks = vector_store.count()
        total_documents = vector_store.document_count()

    # Only delete files inside the managed upload directory
    for path_str in stored_paths:
        candidate = Path(path_str).resolve()
        if upload_dir in candidate.parents:
            candidate.unlink(missing_ok=True)

    return DeleteDocumentResponse(
        message="Document deleted successfully.",
        source=source,
        chunks_deleted=deleted_count,
        total_chunks=total_chunks,
        total_documents=total_documents,
    )


@router.post("/documents/{source}/reindex", response_model=ReindexDocumentResponse)
async def reindex_document(request: Request, source: str):
    settings = _get_settings(request)
    rag_chain = getattr(request.app.state, "rag_chain", None)
    if rag_chain is None:
        raise HTTPException(status_code=503, detail="RAG engine is not initialized.")

    hybrid_retriever = rag_chain.retrieval_pipeline.hybrid_retriever
    vector_store = hybrid_retriever.vector_store
    embedding_generator = hybrid_retriever.embedding_generator
    index_lock = request.app.state.index_lock

    existing_chunks = vector_store.get_document_chunks(source)
    if not existing_chunks:
        raise HTTPException(status_code=404, detail=f"Document '{source}' not found.")

    first_meta = existing_chunks[0].get("metadata") or {}
    candidate_paths = []
    if first_meta.get("stored_path"):
        candidate_paths.append(Path(first_meta["stored_path"]))
    candidate_paths.append(Path("data/raw") / source)

    file_path = next((p for p in candidate_paths if p.exists() and p.is_file()), None)
    if file_path is None:
        raise HTTPException(
            status_code=404,
            detail=f"Source file for '{source}' is no longer available on disk.",
        )

    chunks = await asyncio.to_thread(
        ingest_file,
        str(file_path),
        settings.chunk_size,
        settings.chunk_overlap,
        source,
    )

    if not chunks:
        raise HTTPException(status_code=400, detail="No text extracted during reindexing.")

    file_hash = hashlib.sha256(file_path.read_bytes()).hexdigest()
    uploaded_at = first_meta.get("uploaded_at") or datetime.now(timezone.utc).isoformat()
    for chunk in chunks:
        meta = dict(chunk.get("metadata") or {})
        meta["source"] = source
        meta["file_hash"] = file_hash
        meta["stored_path"] = str(file_path)
        meta["uploaded_at"] = uploaded_at
        chunk["metadata"] = meta

    texts = [chunk["text"] for chunk in chunks]
    embeddings = await asyncio.to_thread(embedding_generator.generate_embeddings, texts)
    embeddings_arr = np.asarray(embeddings, dtype=np.float32)

    with index_lock:
        vector_store.replace_document(source, chunks, embeddings_arr)
        _refresh_bm25(hybrid_retriever, vector_store)
        total_chunks = vector_store.count()

    return ReindexDocumentResponse(
        message="Document reindexed successfully.",
        source=source,
        chunks_indexed=len(chunks),
        total_chunks=total_chunks,
    )
