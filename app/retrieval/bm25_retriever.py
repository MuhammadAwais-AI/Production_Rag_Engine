import re
from typing import Any, Dict, List

from rank_bm25 import BM25Okapi

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "in", "is", "it", "of", "on", "or", "that", "the", "this", "to",
    "was", "were", "with",
})


class BM25Retriever:
    """Keyword-based document chunk retriever using BM25Okapi."""

    def __init__(self, documents: List[Dict[str, Any]]):
        if not isinstance(documents, list) or not documents:
            raise ValueError("Documents must be a non-empty list")

        valid_documents = [
            doc for doc in documents
            if isinstance(doc, dict)
            and isinstance(doc.get("text"), str)
            and doc["text"].strip()
        ]
        if not valid_documents:
            raise ValueError("Documents must contain at least one non-empty text entry")

        self.documents = valid_documents
        self.tokenized_corpus = [
            self._tokenize(doc["text"])
            for doc in self.documents
        ]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        if not isinstance(text, str):
            raise ValueError("Text must be a string")

        tokens = re.findall(r"[a-z0-9]+", text.lower())
        if not tokens:
            return []

        content_tokens = [token for token in tokens if token not in _STOPWORDS]
        return content_tokens if content_tokens else tokens

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string")

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []

        query_token_set = set(query_tokens)
        scores = self.bm25.get_scores(query_tokens)

        scored_indices = []
        for index, raw_score in enumerate(scores):
            score = float(raw_score)
            if score > 0:
                scored_indices.append((index, score))
            else:
                # In very small corpora (1-2 chunks), BM25Okapi IDF can be <= 0 even on exact matches
                overlap = query_token_set & set(self.tokenized_corpus[index])
                if overlap:
                    fallback_score = (len(overlap) / len(query_token_set)) * 1e-3
                    scored_indices.append((index, fallback_score))

        scored_indices.sort(key=lambda pair: pair[1], reverse=True)

        results: List[Dict[str, Any]] = []
        for index, score in scored_indices[:top_k]:
            doc = self.documents[index]
            results.append({
                "chunk_id": doc.get("chunk_id"),
                "document": doc,
                "score": score,
            })

        return results
