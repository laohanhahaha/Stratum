"""Local media budget estimates for provider request projections."""

from __future__ import annotations

import math

from ..types import AudioContent, ImageContent, MediaContent, ModelSpec

ESTIMATED_IMAGE_TOKENS = 1536


def estimate_media_tokens(block: MediaContent, model: ModelSpec | None) -> int:
    if model and model.media_estimator:
        tokens = model.media_estimator(block)
        if type(tokens) is not int or tokens <= 0:
            raise ValueError("Media estimates must be positive integers")
        return tokens
    if isinstance(block, ImageContent):
        if model and model.api == "google-genai" and block.width and block.height:
            return 258 * math.ceil(block.width / 768) * math.ceil(block.height / 768)
        return ESTIMATED_IMAGE_TOKENS
    rate = 32 if isinstance(block, AudioContent) else 300
    return math.ceil(block.duration_seconds * rate)
