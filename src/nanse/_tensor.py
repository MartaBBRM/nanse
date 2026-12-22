"""A tensor as llama.cpp stores it: a type and a shape, which give its bytes."""

from __future__ import annotations

import math
import operator
from dataclasses import dataclass

from nanse._errors import InvalidTensorError
from nanse._ggml import BY_NAME
from nanse._messages import amount, number, shown, type_name

# ggml gives a tensor at most four dimensions.
MOST_DIMENSIONS = 4


@dataclass(frozen=True, slots=True)
class Tensor:
    """A tensor's type and shape, and the weights and bytes they give.

    The type is named as GGUF tools name it, such as "Q4_K" or "F32". The shape is
    written as GGUF writes it, the length of a row first: a matrix of 3 rows of 4096
    weights is (4096, 3). Its lengths are whole numbers, read through ``__index__`` so
    that NumPy integers work, and kept as plain ints. ggml gives every tensor four
    dimensions, the ones not written being 1, so lengths of 1 at the end are dropped, as
    ggml_n_dims drops them, and the same tensor is equal however it was written: (4096,
    3, 1, 1) is kept as (4096, 3), and () as (1,).

    Raises:
        TypeError: The type is not a str, the shape not a tuple, or a length not a whole
            number (a bool is not taken for one).
        InvalidTensorError: The type is not one llama.cpp knows, the shape has more than
            4 dimensions or a negative length, or a row is not whole blocks of the type.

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
        """Check the type and the shape, and keep the lengths as plain ints."""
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
        """Give the number of weights: the lengths of the shape multiplied.

        Example:
            >>> Tensor("F32", (4096,)).weights
            4096

        """
        return math.prod(self.shape)

    @property
    def size(self) -> int:
        """Give the bytes the tensor takes: whole blocks of its type, with no padding.

        Example:
            >>> Tensor("Q6_K", (4096, 3)).size
            10080

        """
        kind = BY_NAME[self.type]
        return self.weights // kind.block * kind.size


def _length(value: object, place: int) -> int:
    """Read one length of a shape as a plain int, and refuse a negative one.

    An int subclass counts at its own value, whatever its ``__index__`` says; other types
    are read through ``__index__``, and one whose ``__index__`` refuses is not a whole
    number.
    """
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
