"""The type of every tensor llama.cpp quantizes a model to, and so the file it makes."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from nanse._architecture import Architecture
    from nanse._tensor import Tensor


def predict(model: Architecture, quantization: str) -> dict[str, Tensor]:
    """Predict the type and shape of every tensor llama.cpp's quantizer writes for a model."""
    raise NotImplementedError
