import logging
import threading
from typing import List, Optional

from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

_MODEL_CACHE: dict[tuple[str, str], SentenceTransformer] = {}
_CACHE_LOCK = threading.Lock()


def _get_cached_model(model_name: str, device: str) -> SentenceTransformer:
    cache_key = (model_name, device)
    with _CACHE_LOCK:
        model = _MODEL_CACHE.get(cache_key)
        if model is None:
            logger.info("Loading embedding model: %s (device=%s)", model_name, device)
            model = SentenceTransformer(model_name, device=device)
            _MODEL_CACHE[cache_key] = model
            logger.info("Embedding model loaded successfully.")
        return model


class EmbeddingGenerator:
    """
    Generate normalized vector embeddings for document chunks and user queries.
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        device: str = "cpu",
        batch_size: int = 32,
    ):
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("Model name cannot be empty.")
        if not isinstance(device, str) or not device.strip():
            raise ValueError("Device cannot be empty.")
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")

        self.model_name = model_name.strip()
        self.device = device.strip()
        self.batch_size = batch_size
        self.model = _get_cached_model(self.model_name, self.device)

    def generate_embeddings(
        self,
        texts: List[str],
        batch_size: Optional[int] = None,
    ) -> List[List[float]]:
        """
        Convert a list of texts into L2-normalized vector embeddings.

        Args:
            texts: List of non-empty document texts.
            batch_size: Optional batch size override.

        Returns:
            List of vector embeddings.
        """
        if not isinstance(texts, list) or not texts:
            raise ValueError("Text list cannot be empty.")

        if not all(isinstance(text, str) and text.strip() for text in texts):
            raise ValueError("All texts must be non-empty strings.")

        effective_batch_size = batch_size if batch_size is not None else self.batch_size
        if (
            not isinstance(effective_batch_size, int)
            or isinstance(effective_batch_size, bool)
            or effective_batch_size <= 0
        ):
            raise ValueError("batch_size must be a positive integer.")

        embeddings = self.model.encode(
            texts,
            batch_size=effective_batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        logger.debug("Generated %d embeddings successfully.", len(embeddings))
        return embeddings.tolist()

    def generate_query_embedding(self, query: str) -> List[float]:
        """
        Generate an L2-normalized embedding for a user query.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        embedding = self.model.encode(
            query.strip(),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        return embedding.tolist()
