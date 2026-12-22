"""Reading the tensors of a GGUF file from its header, as llama.cpp reads them."""

from __future__ import annotations

from typing import TYPE_CHECKING, BinaryIO

if TYPE_CHECKING:
    import os

    from nanse._tensor import Tensor


def read_gguf(path: str | os.PathLike[str]) -> dict[str, Tensor]:
    """Read the type and shape of every tensor in a GGUF file, from its header alone."""
    raise NotImplementedError


class _Header:
    """The header of an open GGUF file, read in order, never past the end of the file."""

    def __init__(self, file: BinaryIO, size: int) -> None:
        self._file = file
        self.left = size

    def take(self, count: int) -> bytes:
        """Read the next `count` bytes."""
        raise NotImplementedError


def _check_start(header: _Header) -> None:
    """Check that the file begins as GGUF does, in a version llama.cpp reads."""
    raise NotImplementedError
