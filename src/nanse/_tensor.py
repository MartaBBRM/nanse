"""A tensor as llama.cpp stores it: a type and a shape, which give its bytes."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Tensor:
    """A tensor's type and shape, and the weights and bytes they give."""

    type: str
    shape: tuple[int, ...]

    def __post_init__(self) -> None:
        """Check the type and the shape, and keep the lengths as plain ints."""
        raise NotImplementedError

    @property
    def weights(self) -> int:
        """Give the number of weights: the lengths of the shape multiplied."""
        raise NotImplementedError

    @property
    def size(self) -> int:
        """Give the bytes the tensor takes: whole blocks of its type, with no padding."""
        raise NotImplementedError
