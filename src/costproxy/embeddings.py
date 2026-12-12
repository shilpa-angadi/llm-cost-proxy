"""Dense embeddings via model2vec static vectors — the semantic cache's similarity signal.

Static vectors (``potion-base-8M``, ~30 MB, distilled from a sentence transformer) mean the proxy
needs no torch and no embedding API: it can decide whether two prompts are "the same question"
locally, in microseconds, which is the whole point of a cache that sits in front of a paid model.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

MODEL_NAME = "minishlab/potion-base-8M"


@lru_cache(maxsize=1)
def _get_model() -> Any:
    from model2vec import StaticModel

    return StaticModel.from_pretrained(MODEL_NAME)


def embed(texts: list[str]) -> NDArray[np.float32]:
    """Embed and L2-normalise, so a dot product between rows is cosine similarity."""
    vectors = np.asarray(_get_model().encode(texts), dtype=np.float32)
    if vectors.ndim == 1:
        vectors = vectors.reshape(1, -1)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return cast("NDArray[np.float32]", vectors / norms)


def embed_one(text: str) -> NDArray[np.float32]:
    """Embed a single string to a 1-D normalised vector."""
    return cast("NDArray[np.float32]", embed([text])[0])
