"""The semantic cache: reuse a past answer when a new prompt is close enough to an old one.

Each stored prompt keeps its normalised embedding. A lookup embeds the new prompt and takes the best
cosine similarity against the store; at or above the threshold it is a hit and the stored answer is
returned. That is the whole value proposition — and the whole risk. Two prompts can be *similar* yet
need *different* answers ("reset my password" vs "change my password"), and a threshold set too low
serves the wrong one. How often that happens is not assumed here; it is measured, in ``eval.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from costproxy.embeddings import embed_one


@dataclass(frozen=True, slots=True)
class CacheHit:
    answer: str
    completion_tokens: int
    similarity: float


@dataclass(slots=True)
class _Entry:
    prompt: str
    answer: str
    completion_tokens: int
    vector: NDArray[np.float32]


@dataclass(slots=True)
class SemanticCache:
    """Append-only prompt→answer store keyed by embedding similarity."""

    threshold: float
    _entries: list[_Entry] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self._entries)

    def lookup(self, prompt: str) -> CacheHit | None:
        """The stored answer for the closest prompt, if its similarity clears the threshold."""
        if not self._entries:
            return None
        query = embed_one(prompt)
        sims = np.array([float(e.vector @ query) for e in self._entries])
        best = int(np.argmax(sims))
        if sims[best] >= self.threshold:
            e = self._entries[best]
            return CacheHit(e.answer, e.completion_tokens, round(float(sims[best]), 4))
        return None

    def add(self, prompt: str, answer: str, completion_tokens: int) -> None:
        self._entries.append(_Entry(prompt, answer, completion_tokens, embed_one(prompt)))
