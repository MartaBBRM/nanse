import pytest

import nanse
from nanse import (
    InvalidFileError,
    InvalidModelError,
    InvalidTensorError,
    NanseError,
    UnsupportedQuantizationError,
)


@pytest.mark.parametrize(
    "error",
    [InvalidTensorError, InvalidModelError, UnsupportedQuantizationError, InvalidFileError],
)
def test_every_error_for_a_wrong_value_is_a_nanse_error(error: type[Exception]) -> None:
    assert issubclass(error, NanseError)
    assert issubclass(NanseError, ValueError)


@pytest.mark.parametrize(
    "error",
    [
        NanseError,
        InvalidTensorError,
        InvalidModelError,
        UnsupportedQuantizationError,
        InvalidFileError,
    ],
)
def test_errors_are_named_from_the_package(error: type[Exception]) -> None:
    assert error.__module__ == "nanse"
    assert getattr(nanse, error.__name__) is error
