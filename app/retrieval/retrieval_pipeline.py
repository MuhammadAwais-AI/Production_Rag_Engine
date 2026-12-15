from typing import Any, Dict, List, Optional


class RetrievalPipeline:
    """Two-stage retrieval orchestrator: Hybrid RRF retrieval followed by optional Cross-Encoder reranking."""

    def __init__(self, hybrid_retriever: Any, reranker: Optional[Any] = None):
        if hybrid_retriever is None:
            raise ValueError("Hybrid retriever is required")

        self.hybrid_retriever = hybrid_retriever
        self.reranker = reranker

    def retrieve(
        self,
        query: str,
        candidate_k: int = 20,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty")

        if not isinstance(candidate_k, int) or isinstance(candidate_k, bool) or candidate_k <= 0:
            raise ValueError("candidate_k must be a positive integer")

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        if getattr(self.hybrid_retriever, "is_empty", False):
            return []

        effective_candidate_k = max(candidate_k, top_k)

        candidates = self.hybrid_retriever.retrieve(
            query,
            top_k=effective_candidate_k,
        )

        if not candidates:
            return []

        if self.reranker is None:
            return candidates[:top_k]

        return self.reranker.rerank(
            query,
            candidates,
            top_k=top_k,
        )
