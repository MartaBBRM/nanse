"""The nanse command: read a GGUF file, or predict one, and show where its bytes go."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    """Run the nanse command with `argv`, or the command line, and give its exit status."""
    raise NotImplementedError


def _bits_per_weight(size: int, weights: int) -> str:
    """Write the bits a weight takes on average, to three places, rounded half up."""
    raise NotImplementedError
