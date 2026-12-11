from typing import Any, Dict, List


def _safe_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


class RAGChain:
    """End-to-end Retrieval-Augmented Generation chain with citations."""

    def __init__(self, retrieval_pipeline: Any, prompt_builder: Any, llm_client: Any):
        if retrieval_pipeline is None:
            raise ValueError("Retrieval pipeline is required")

        if prompt_builder is None:
            raise ValueError("Prompt builder is required")

        if llm_client is None:
            raise ValueError("LLM client is required")

        self.retrieval_pipeline = retrieval_pipeline
        self.prompt_builder = prompt_builder
        self.llm_client = llm_client

    @staticmethod
    def _build_citations(documents: List[Dict[str, Any]]) -> tuple[List[str], List[Dict[str, Any]]]:
        sources: List[str] = []
        citations: List[Dict[str, Any]] = []

        for item in documents:
            doc = item.get("document") or {}
            metadata = doc.get("metadata") or {}
            text = (doc.get("text") or "").strip()
            source = metadata.get("source")

            if source and source not in sources:
                sources.append(source)

            excerpt = text[:240] + ("..." if len(text) > 240 else "")
            citations.append({
                "source": source or "Unknown",
                "page": _safe_int(metadata.get("page")),
                "section": metadata.get("section"),
                "chunk_index": _safe_int(metadata.get("chunk_index")),
                "chunk_id": item.get("chunk_id"),
                "rerank_score": (
                    round(float(item["rerank_score"]), 4)
                    if item.get("rerank_score") is not None
                    else None
                ),
                "rrf_score": (
                    round(float(item["score"]), 6)
                    if item.get("score") is not None
                    else None
                ),
                "retrieval_sources": list(item.get("retrieval_sources") or []),
                "excerpt": excerpt,
            })

        return sources, citations

    def run(self, query: str, candidate_k: int = 20, top_k: int = 5) -> Dict[str, Any]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty")

        if not isinstance(candidate_k, int) or isinstance(candidate_k, bool) or candidate_k <= 0:
            raise ValueError("candidate_k must be a positive integer")

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        documents = self.retrieval_pipeline.retrieve(
            query,
            candidate_k=candidate_k,
            top_k=top_k,
        )

        if not documents:
            return {
                "answer": "I couldn't find relevant information in the provided documents.",
                "sources": [],
                "citations": [],
                "retrieved_documents": [],
                "retrieval_info": {
                    "candidate_k": candidate_k,
                    "top_k": top_k,
                    "retrieved_count": 0,
                },
            }

        prompt = self.prompt_builder.build_prompt(query, documents)
        answer = self.llm_client.generate(prompt)
        sources, citations = self._build_citations(documents)

        return {
            "answer": answer,
            "sources": sources,
            "citations": citations,
            "retrieved_documents": documents,
            "retrieval_info": {
                "candidate_k": candidate_k,
                "top_k": top_k,
                "retrieved_count": len(documents),
            },
        }
