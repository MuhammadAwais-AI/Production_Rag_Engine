import logging
import threading
from typing import Any, Dict, List

from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)

_RERANKER_CACHE: dict[tuple[str, str], CrossEncoder] = {}
_CACHE_LOCK = threading.Lock()


def _get_cached_cross_encoder(model_name: str, device: str) -> CrossEncoder:
    cache_key = (model_name, device)
    with _CACHE_LOCK:
        model = _RERANKER_CACHE.get(cache_key)
        if model is None:
            logger.info("Loading CrossEncoder reranker: %s (device=%s)", model_name, device)
            model = CrossEncoder(model_name, device=device)
            _RERANKER_CACHE[cache_key] = model
            logger.info("CrossEncoder reranker loaded successfully.")
        return model


class Reranker:
    """Rerank hybrid retrieval candidates using a Cross-Encoder model."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: str = "cpu",
        batch_size: int = 32,
    ):
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("Model name cannot be empty")
        if not isinstance(device, str) or not device.strip():
            raise ValueError("Device cannot be empty")
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")

        self.model_name = model_name.strip()
        self.device = device.strip()
        self.batch_size = batch_size
        self.model = _get_cached_cross_encoder(self.model_name, self.device)

    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty")

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        if not isinstance(documents, list):
            raise ValueError("Documents must be a list")

        if not documents:
            return []

        valid_items: List[Dict[str, Any]] = []
        pairs: List[tuple[str, str]] = []

        for item in documents:
            if not isinstance(item, dict):
                raise ValueError("Each candidate must be a dictionary")
            document = item.get("document")
            if not isinstance(document, dict):
                raise ValueError("Candidate is missing 'document' dictionary")
            text = document.get("text")
            if not isinstance(text, str) or not text.strip():
                continue
            valid_items.append(item)
            pairs.append((query.strip(), text))

        if not pairs:
            return []

        batch_size = getattr(self, "batch_size", 32)
        try:
            scores = self.model.predict(pairs, batch_size=batch_size, show_progress_bar=False)
        except TypeError:
            # Support test doubles whose predict(pairs) takes only one positional argument
            scores = self.model.predict(pairs)

        reranked: List[Dict[str, Any]] = []
        for item, score in zip(valid_items, scores):
            result = item.copy()
            result["rerank_score"] = float(score)
            reranked.append(result)

        reranked.sort(key=lambda x: x["rerank_score"], reverse=True)
        return reranked[:top_k]
