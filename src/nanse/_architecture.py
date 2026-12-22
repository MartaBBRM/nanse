"""The tensors llama.cpp writes for a model, from the model's config.json."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping


@dataclass(frozen=True, slots=True)
class Architecture:
    """The sizes of a model that decide which tensors its GGUF file holds, and their shapes."""

    model_type: str
    layers: int
    embedding: int
    feed_forward: int
    heads: int
    kv_heads: int
    head: int
    vocabulary: int
    tied: bool
    rope_factors: bool

    def __post_init__(self) -> None:
        """Check the model type, the sizes and the flags."""
        raise NotImplementedError

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> Architecture:
        """Read the architecture from a model's config.json, as llama.cpp's converter does."""
        raise NotImplementedError

    @property
    def shapes(self) -> dict[str, tuple[int, ...]]:
        """Give the shape of every tensor, row length first, as in the GGUF file."""
        raise NotImplementedError
