import logging
from typing import Any, Dict, List, Optional

from app.retrieval.bm25_retriever import BM25Retriever

logger = logging.getLogger(__name__)


class HybridRetriever:
    """
    Combine dense vector similarity search and sparse BM25 retrieval
    using Reciprocal Rank Fusion (RRF).
    """

    def __init__(
        self,
        documents: List[Dict[str, Any]],
        vector_store: Any,
        embedding_generator: Any,
        rrf_k: int = 60,
        vector_weight: float = 1.0,
        bm25_weight: float = 1.0,
        allow_empty: bool = False,
    ):
        if not isinstance(documents, list) or (not documents and not allow_empty):
            raise ValueError("Documents must be a non-empty list")

        if not isinstance(rrf_k, int) or isinstance(rrf_k, bool) or rrf_k <= 0:
            raise ValueError("rrf_k must be a positive integer")

        if vector_weight < 0 or bm25_weight < 0 or (vector_weight == 0 and bm25_weight == 0):
            raise ValueError("Retrieval weights must be non-negative and not both zero")

        self.vector_store = vector_store
        self.embedding_generator = embedding_generator
        self.rrf_k = rrf_k
        self.vector_weight = float(vector_weight)
        self.bm25_weight = float(bm25_weight)
        self.bm25_retriever: Optional[BM25Retriever] = (
            BM25Retriever(documents) if documents else None
        )

    @property
    def is_empty(self) -> bool:
        return self.bm25_retriever is None

    def update_documents(self, documents: List[Dict[str, Any]]) -> None:
        """Rebuild the internal BM25 index after document additions or deletions."""
        if not isinstance(documents, list):
            raise ValueError("Documents must be a list")

        valid_docs = [
            doc for doc in documents
            if isinstance(doc, dict)
            and isinstance(doc.get("text"), str)
            and doc["text"].strip()
        ]

        if not valid_docs:
            self.bm25_retriever = None
            logger.info("BM25 index cleared (no indexed documents).")
            return

        self.bm25_retriever = BM25Retriever(valid_docs)
        logger.info("BM25 index rebuilt with %d unique chunks.", len(valid_docs))

    @staticmethod
    def _normalize_dedup_key(text: str) -> str:
        return " ".join(text.split()).strip().lower()

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty")

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        query_embedding = self.embedding_generator.generate_query_embedding(query)

        vector_results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
        ) or {}

        bm25_results = (
            self.bm25_retriever.retrieve(query=query, top_k=top_k)
            if self.bm25_retriever is not None
            else []
        )

        fused_results: Dict[str, Dict[str, Any]] = {}
        id_to_key: Dict[str, str] = {}

        def add_result(
            text: str,
            metadata: Optional[Dict[str, Any]],
            chunk_id: Optional[str],
            rank: int,
            source: str,
            weight: float,
            raw_score: Optional[float] = None,
        ) -> None:
            if not isinstance(text, str) or not text.strip():
                return

            dedup_key = (
                id_to_key[chunk_id]
                if chunk_id and chunk_id in id_to_key
                else self._normalize_dedup_key(text)
            )

            if dedup_key not in fused_results:
                fused_results[dedup_key] = {
                    "chunk_id": chunk_id,
                    "document": {
                        "text": text,
                        "metadata": dict(metadata) if isinstance(metadata, dict) else {},
                    },
                    "score": 0.0,
                    "retrieval_sources": [],
                }
            elif not fused_results[dedup_key]["chunk_id"] and chunk_id:
                fused_results[dedup_key]["chunk_id"] = chunk_id

            if chunk_id:
                id_to_key[chunk_id] = dedup_key

            entry = fused_results[dedup_key]
            entry["score"] += weight / (self.rrf_k + rank)

            if source not in entry["retrieval_sources"]:
                entry["retrieval_sources"].append(source)

            if raw_score is not None:
                entry[f"{source}_score"] = float(raw_score)

            if not entry["document"]["metadata"] and isinstance(metadata, dict) and metadata:
                entry["document"]["metadata"] = dict(metadata)

        # Vector search results
        vector_documents = (vector_results.get("documents") or [[]])[0]
        vector_metadatas = (vector_results.get("metadatas") or [[]])[0]
        vector_ids = (vector_results.get("ids") or [[]])[0]
        vector_distances = (vector_results.get("distances") or [[]])[0]

        for index, text in enumerate(vector_documents):
            metadata = vector_metadatas[index] if index < len(vector_metadatas) else {}
            chunk_id = vector_ids[index] if index < len(vector_ids) else None
            similarity = (
                max(0.0, 1.0 - float(vector_distances[index]))
                if index < len(vector_distances)
                else None
            )

            add_result(
                text=text,
                metadata=metadata,
                chunk_id=chunk_id,
                rank=index + 1,
                source="vector",
                weight=self.vector_weight,
                raw_score=similarity,
            )

        # BM25 results
        for rank, item in enumerate(bm25_results, start=1):
            document = item["document"]
            chunk_id = item.get("chunk_id") or document.get("chunk_id")

            add_result(
                text=document["text"],
                metadata=document.get("metadata", {}),
                chunk_id=chunk_id,
                rank=rank,
                source="bm25",
                weight=self.bm25_weight,
                raw_score=item.get("score"),
            )

        ranked_results = sorted(
            fused_results.values(),
            key=lambda item: item["score"],
            reverse=True,
        )

        return ranked_results[:top_k]
