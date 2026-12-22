"""Predict a llama.cpp GGUF file from a model's config.json, before the file exists."""

from nanse._architecture import Architecture
from nanse._errors import InvalidFileError, InvalidModelError, InvalidTensorError, NanseError
from nanse._gguf import read_gguf
from nanse._tensor import Tensor

__version__ = "0.1.0.dev0"

__all__ = [
    "Architecture",
    "InvalidFileError",
    "InvalidModelError",
    "InvalidTensorError",
    "NanseError",
    "Tensor",
    "__version__",
    "read_gguf",
]

# Report errors as `nanse.X` in tracebacks rather than `nanse._errors.X`.
for _error in (NanseError, InvalidTensorError, InvalidModelError, InvalidFileError):
    _error.__module__ = __name__
del _error
