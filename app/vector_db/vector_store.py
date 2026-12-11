import hashlib
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb
import numpy as np

logger = logging.getLogger(__name__)


class VectorStore:
    """
    Manage document chunks, metadata, and embeddings using persistent ChromaDB.
    """

    def __init__(
        self,
        collection_name: str = "rag_documents",
        persist_directory: str = "data/chroma",
    ):
        if not isinstance(collection_name, str) or not collection_name.strip():
            raise ValueError("Collection name cannot be empty.")

        if not isinstance(persist_directory, str) or not persist_directory.strip():
            raise ValueError("Persist directory cannot be empty.")

        self.collection_name = collection_name.strip()
        self.persist_directory = persist_directory.strip()

        Path(self.persist_directory).mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(path=self.persist_directory)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @staticmethod
    def _build_chunk_id(chunk: Dict, index: int, seen_ids: set[str]) -> str:
        explicit_id = chunk.get("chunk_id")
        metadata = chunk.get("metadata") or {}
        if not explicit_id:
            explicit_id = metadata.get("chunk_id")

        if isinstance(explicit_id, str) and explicit_id.strip():
            candidate = explicit_id.strip()
        else:
            source = str(metadata.get("source", "unknown")).strip() or "unknown"
            chunk_idx = metadata.get("chunk_index", index)
            candidate = f"chunk_{chunk_idx}_{source}"

        if candidate in seen_ids:
            digest = hashlib.sha256(
                f"{candidate}:{index}:{chunk.get('text', '')}".encode("utf-8")
            ).hexdigest()[:8]
            candidate = f"{candidate}_{digest}"

        seen_ids.add(candidate)
        return candidate

    @staticmethod
    def _sanitize_metadata(metadata: Dict[str, Any]) -> Dict[str, str]:
        sanitized: Dict[str, str] = {}
        for key, value in metadata.items():
            if value is not None:
                sanitized[str(key)] = str(value)
        return sanitized

    def add_documents(
        self,
        chunks: List[Dict],
        embeddings: np.ndarray | List[List[float]],
    ) -> List[str]:
        """
        Validate and upsert document chunks with embeddings into ChromaDB.

        Returns:
            List of stored chunk IDs.
        """
        if not isinstance(chunks, list):
            raise ValueError("Chunks must be a list.")

        if not chunks:
            if len(embeddings) != 0:
                raise ValueError("Chunks and embeddings must have equal lengths.")
            return []

        embeddings_array = np.asarray(embeddings, dtype=np.float32)

        if len(chunks) != len(embeddings_array):
            raise ValueError("Chunks and embeddings must have equal lengths.")

        if embeddings_array.ndim != 2:
            raise ValueError("Embeddings must be a 2D array.")

        if not np.isfinite(embeddings_array).all():
            raise ValueError("Embeddings contain invalid values.")

        if embeddings_array.shape[1] == 0:
            raise ValueError("Embedding dimensions cannot be zero.")

        for chunk in chunks:
            if not isinstance(chunk, dict):
                raise ValueError("Each chunk must be a dictionary.")
            if not isinstance(chunk.get("text"), str) or not chunk["text"].strip():
                raise ValueError("Every chunk must contain non-empty text.")

        seen_ids: set[str] = set()
        ids = [
            self._build_chunk_id(chunk, idx, seen_ids)
            for idx, chunk in enumerate(chunks)
        ]

        documents = [chunk["text"] for chunk in chunks]
        metadatas = [
            self._sanitize_metadata(chunk.get("metadata") or {})
            for chunk in chunks
        ]

        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings_array.tolist(),
            metadatas=metadatas,
        )

        logger.info("Upserted %d chunks into collection '%s'.", len(ids), self.collection_name)
        return ids

    def search(
        self,
        query_embedding: np.ndarray | List[float],
        top_k: int = 5,
        where: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Search ChromaDB for the top_k most similar chunks."""
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be positive.")

        total_count = self.collection.count()
        if total_count == 0:
            return {
                "ids": [[]],
                "documents": [[]],
                "metadatas": [[]],
                "distances": [[]],
            }

        query_vec = np.asarray(query_embedding, dtype=np.float32)

        if query_vec.ndim != 1:
            raise ValueError("Query embedding must be a 1D vector.")

        if not np.isfinite(query_vec).all():
            raise ValueError("Query embedding contains invalid values.")

        if query_vec.shape[0] == 0:
            raise ValueError("Query embedding cannot be empty.")

        query_kwargs: Dict[str, Any] = {
            "query_embeddings": [query_vec.tolist()],
            "n_results": min(top_k, total_count),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            query_kwargs["where"] = where

        return self.collection.query(**query_kwargs)

    def get_all_documents(self) -> List[Dict[str, Any]]:
        """Return all stored chunks with IDs, texts, and metadata."""
        if self.collection.count() == 0:
            return []

        stored = self.collection.get(include=["documents", "metadatas"])
        results: List[Dict[str, Any]] = []

        for chunk_id, text, metadata in zip(
            stored.get("ids") or [],
            stored.get("documents") or [],
            stored.get("metadatas") or [],
        ):
            if not isinstance(text, str) or not text.strip():
                continue
            results.append({
                "chunk_id": chunk_id,
                "text": text,
                "metadata": metadata or {},
            })

        return results

    def get_document_chunks(self, source: str) -> List[Dict[str, Any]]:
        """Return all stored chunks belonging to a specific source filename."""
        if not isinstance(source, str) or not source.strip():
            raise ValueError("Source must be a non-empty string.")

        if self.collection.count() == 0:
            return []

        stored = self.collection.get(
            where={"source": source.strip()},
            include=["documents", "metadatas"],
        )

        chunks: List[Dict[str, Any]] = []
        for chunk_id, text, metadata in zip(
            stored.get("ids") or [],
            stored.get("documents") or [],
            stored.get("metadatas") or [],
        ):
            chunks.append({
                "chunk_id": chunk_id,
                "text": text,
                "metadata": metadata or {},
            })

        chunks.sort(
            key=lambda item: int(item["metadata"]["chunk_index"])
            if str(item["metadata"].get("chunk_index", "")).isdigit()
            else 0
        )
        return chunks

    def has_source(self, source: str) -> bool:
        """Check whether at least one chunk exists for the given source."""
        if not isinstance(source, str) or not source.strip():
            return False
        if self.collection.count() == 0:
            return False
        stored = self.collection.get(
            where={"source": source.strip()},
            include=[],
        )
        return bool(stored.get("ids"))

    def find_source_by_hash(self, file_hash: str) -> Optional[str]:
        """Return the existing source name if a document with `file_hash` is indexed."""
        if not isinstance(file_hash, str) or not file_hash.strip():
            return None
        if self.collection.count() == 0:
            return None
        stored = self.collection.get(
            where={"file_hash": file_hash.strip()},
            include=["metadatas"],
        )
        metadatas = stored.get("metadatas") or []
        if not metadatas:
            return None
        return (metadatas[0] or {}).get("source")

    def delete_by_source(self, source: str) -> int:
        """Delete all chunks associated with `source` and return the count deleted."""
        if not isinstance(source, str) or not source.strip():
            raise ValueError("Source must be a non-empty string.")

        if self.collection.count() == 0:
            return 0

        stored = self.collection.get(
            where={"source": source.strip()},
            include=[],
        )
        ids = stored.get("ids") or []
        if not ids:
            return 0

        self.collection.delete(ids=ids)
        logger.info("Deleted %d chunks for source '%s'.", len(ids), source.strip())
        return len(ids)

    def replace_document(
        self,
        source: str,
        chunks: List[Dict],
        embeddings: np.ndarray | List[List[float]],
    ) -> List[str]:
        """Atomically replace all existing chunks for `source` with new chunks."""
        if not isinstance(source, str) or not source.strip():
            raise ValueError("Source must be a non-empty string.")

        self.delete_by_source(source.strip())
        return self.add_documents(chunks, embeddings)

    def list_documents(self) -> List[Dict[str, Any]]:
        """List unique indexed source documents with chunk counts and metadata."""
        all_chunks = self.get_all_documents()
        grouped: Dict[str, Dict[str, Any]] = {}

        for item in all_chunks:
            metadata = item.get("metadata") or {}
            source = metadata.get("source", "unknown")
            if source not in grouped:
                grouped[source] = {
                    "source": source,
                    "doc_type": metadata.get("doc_type", "unknown"),
                    "chunk_count": 0,
                    "file_hash": metadata.get("file_hash"),
                    "stored_path": metadata.get("stored_path"),
                    "uploaded_at": metadata.get("uploaded_at"),
                }
            grouped[source]["chunk_count"] += 1

        return sorted(grouped.values(), key=lambda doc: doc["source"].lower())

    def document_count(self) -> int:
        """Return the number of unique source documents stored."""
        return len(self.list_documents())

    def count(self) -> int:
        """Return total number of stored chunks."""
        return self.collection.count()
