"""The exceptions Nanse raises."""


class NanseError(ValueError):
    """Base of Nanse's errors for wrong values; a wrong type raises TypeError."""


class InvalidTensorError(NanseError):
    """A tensor's type or shape is not one llama.cpp can store."""


class InvalidModelError(NanseError):
    """A model's config or architecture is not one Nanse can read."""


class UnsupportedQuantizationError(NanseError):
    """A quantization label Nanse does not predict."""


class InvalidFileError(NanseError):
    """A GGUF file is damaged, or llama.cpp would not load it."""
