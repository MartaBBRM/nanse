"""A tensor's type and shape, and the bytes they take in llama.cpp."""

from __future__ import annotations

import math
import operator
from dataclasses import dataclass

from nanse._errors import InvalidTensorError
from nanse._ggml import BY_NAME
from nanse._messages import amount, number, shown, type_name

MOST_DIMENSIONS = 4
# llama.cpp counts the weights of a tensor in a signed 64-bit number.
MOST_WEIGHTS = 2**63 - 1


@dataclass(frozen=True, slots=True)
class Tensor:
    """A tensor's type, such as "Q4_K", and shape, row length first, as in GGUF.

    Lengths may be any whole numbers, NumPy's included, and are kept as ints. Trailing
    lengths of 1 are dropped, as ggml_n_dims drops them, so (4096, 3, 1, 1) == (4096, 3),
    and () becomes (1,).

    Raises:
        TypeError: The type is not a str, the shape not a tuple, or a length not a whole
            number; a bool is not one.
        InvalidTensorError: The type is unknown to llama.cpp, the shape has more than 4
            lengths or a negative one, or a row is not whole blocks of the type.

    Example:
        >>> tensor = Tensor("Q4_K", (4096, 3, 1, 1))
        >>> tensor
        Tensor(type='Q4_K', shape=(4096, 3))
        >>> tensor.weights, tensor.size
        (12288, 6912)
    """

    type: str
    shape: tuple[int, ...]

    def __post_init__(self) -> None:
        """Check the type and the shape, and keep the shape as ggml sees it."""
        if not isinstance(self.type, str):
            msg = f"the type must be a str such as 'Q4_K', not {type_name(self.type)}"
            raise TypeError(msg)
        if self.type not in BY_NAME:
            msg = f"{shown(self.type)} is not a tensor type llama.cpp knows"
            raise InvalidTensorError(msg)
        if not isinstance(self.shape, tuple):
            msg = f"the shape must be a tuple, not {type_name(self.shape)}"
            raise TypeError(msg)
        if len(self.shape) > MOST_DIMENSIONS:
            msg = (
                f"the shape has {len(self.shape)} dimensions,"
                f" more than the {MOST_DIMENSIONS} a tensor can have"
            )
            raise InvalidTensorError(msg)
        shape = tuple(_length(value, place) for place, value in enumerate(self.shape))
        shape = shape or (1,)
        while len(shape) > 1 and shape[-1] == 1:
            shape = shape[:-1]
        object.__setattr__(self, "shape", shape)
        block = BY_NAME[self.type].block
        if shape[0] % block:
            msg = (
                f"a row of {amount(shape[0], 'weight')} is not whole blocks"
                f" of {block}, as {self.type} keeps them"
            )
            raise InvalidTensorError(msg)

    @property
    def weights(self) -> int:
        """Give the number of weights.

        Example:
            >>> Tensor("F32", (4096, 2)).weights
            8192
        """
        return math.prod(self.shape)

    @property
    def size(self) -> int:
        """Give the bytes the tensor takes, without padding.

        Example:
            >>> Tensor("Q6_K", (4096, 3)).size
            10080
        """
        kind = BY_NAME[self.type]
        return self.weights // kind.block * kind.size


def _length(value: object, place: int) -> int:
    """Read one length as an int: an int subclass at its own value, others by __index__."""
    kind = type(value)
    if issubclass(kind, bool):
        length = None
    elif issubclass(kind, int):
        length = int.__index__(value)  # type: ignore[arg-type]
    else:
        try:
            length = int.__index__(operator.index(value))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            length = None
    if length is None:
        msg = f"length {place} of the shape is a {type_name(value)}, not a whole number"
        raise TypeError(msg)
    if length < 0:
        msg = f"length {place} of the shape is {number(length)}, below 0"
        raise InvalidTensorError(msg)
    return length
