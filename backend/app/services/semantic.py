from functools import lru_cache
import logging

import numpy as np

from app.config import get_settings
from app.services.vector import cosine_text


settings = get_settings()
logger = logging.getLogger(__name__)


def semantic_similarity(left: str, right: str) -> float:
    if not left.strip() or not right.strip():
        return 0.0
    model = _load_model()
    if model is None:
        return cosine_text(left, right)

    embeddings = model.encode([left, right], normalize_embeddings=True)
    return max(0.0, min(1.0, float(np.dot(embeddings[0], embeddings[1]))))


@lru_cache(maxsize=1)
def _load_model():
    try:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(settings.embedding_model, local_files_only=True)
    except Exception as exc:
        logger.warning("Semantic embedding model unavailable; falling back to token cosine: %s", exc)
        return None
