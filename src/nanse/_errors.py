"""The exceptions Nanse raises."""


class NanseError(ValueError):
    """Base class for the errors Nanse raises when a value is wrong.

    An argument of the wrong type, such as a list for a shape, raises TypeError instead.
    """


class InvalidTensorError(NanseError):
    """A tensor's type or shape cannot be: an unknown type, a negative length, a part block."""


class InvalidFileError(NanseError):
    """A GGUF file is damaged, or is not one that llama.cpp loads."""
