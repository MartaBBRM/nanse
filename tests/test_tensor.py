from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from nanse import InvalidTensorError, Tensor

pytestmark = pytest.mark.xfail(strict=True, raises=NotImplementedError, reason="red: not built")

# A block of each type: its weights and its bytes, as llama.cpp at 71cc0a444 gives them
# (ggml_blck_size and ggml_type_size, printed by a program built against it).
_LLAMA_CPP_BLOCKS = {
    "F32": (1, 4),
    "F16": (1, 2),
    "Q4_0": (32, 18),
    "Q4_1": (32, 20),
    "Q5_0": (32, 22),
    "Q5_1": (32, 24),
    "Q8_0": (32, 34),
    "Q8_1": (32, 36),
    "Q2_K": (256, 84),
    "Q3_K": (256, 110),
    "Q4_K": (256, 144),
    "Q5_K": (256, 176),
    "Q6_K": (256, 210),
    "Q8_K": (256, 292),
    "IQ2_XXS": (256, 66),
    "IQ2_XS": (256, 74),
    "IQ3_XXS": (256, 98),
    "IQ1_S": (256, 50),
    "IQ4_NL": (32, 18),
    "IQ3_S": (256, 110),
    "IQ2_S": (256, 82),
    "IQ4_XS": (256, 136),
    "I8": (1, 1),
    "I16": (1, 2),
    "I32": (1, 4),
    "I64": (1, 8),
    "F64": (1, 8),
    "IQ1_M": (256, 56),
    "BF16": (1, 2),
    "TQ1_0": (256, 54),
    "TQ2_0": (256, 66),
    "MXFP4": (32, 17),
    "NVFP4": (64, 36),
    "Q1_0": (128, 18),
    "Q2_0": (64, 18),
    "F8_E4M3": (1, 1),
    "PTQ1_0": (128, 28),
}


class _LyingInt(int):
    """An int that says, through __index__, that it is another number."""

    def __index__(self) -> int:
        return 7


class _Index:
    """A whole number that is not an int, as a NumPy integer is."""

    def __init__(self, value: Any) -> None:
        self.value = value

    def __index__(self) -> Any:
        return self.value


class _RefusingIndex:
    """A type whose __index__ says the value is not a whole number."""

    def __index__(self) -> int:
        msg = "not a whole number"
        raise ValueError(msg)


class TestSize:
    @pytest.mark.parametrize(("kind", "block"), _LLAMA_CPP_BLOCKS.items())
    def test_a_block_of_every_type_takes_its_bytes_in_llama_cpp(
        self, kind: str, block: tuple[int, int]
    ) -> None:
        weights, size = block
        assert Tensor(kind, (weights,)).size == size

    def test_a_matrix_takes_its_blocks_row_after_row(self) -> None:
        tensor = Tensor("Q6_K", (4096, 3))
        assert (tensor.weights, tensor.size) == (12288, 48 * 210)

    def test_every_length_of_the_shape_multiplies_the_weights(self) -> None:
        tensor = Tensor("Q8_0", (64, 3, 2, 5))
        assert (tensor.weights, tensor.size) == (1920, 60 * 34)

    def test_a_tensor_of_no_dimensions_holds_one_weight(self) -> None:
        tensor = Tensor("F32", ())
        assert (tensor.shape, tensor.weights, tensor.size) == ((1,), 1, 4)

    def test_a_tensor_with_a_length_of_zero_is_empty(self) -> None:
        tensor = Tensor("Q4_K", (256, 0))
        assert (tensor.weights, tensor.size) == (0, 0)


@given(
    kind=st.sampled_from(sorted(_LLAMA_CPP_BLOCKS)),
    blocks=st.integers(0, 64),
    first=st.integers(0, 1000),
    second=st.integers(0, 1000),
)
def test_rows_add_up_to_the_size_of_the_tensor_they_make(
    kind: str, blocks: int, first: int, second: int
) -> None:
    row = blocks * _LLAMA_CPP_BLOCKS[kind][0]
    together = Tensor(kind, (row, first + second)).size
    assert together == Tensor(kind, (row, first)).size + Tensor(kind, (row, second)).size


class TestShape:
    def test_lengths_are_kept_as_plain_ints(self) -> None:
        tensor = Tensor("F16", (_Index(8), 2))  # type: ignore[arg-type]
        assert tensor.shape == (8, 2)
        assert all(type(length) is int for length in tensor.shape)

    def test_an_int_subclass_counts_at_its_own_value(self) -> None:
        tensor = Tensor("F32", (_LyingInt(3),))
        assert tensor.shape == (3,)
        assert type(tensor.shape[0]) is int

    # Python still takes such an __index__, with a warning that it may stop.
    @pytest.mark.filterwarnings("ignore:.*strict subclass of int:DeprecationWarning")
    def test_an_index_that_gives_an_int_subclass_counts_at_its_own_value(self) -> None:
        tensor = Tensor("F32", (_Index(_LyingInt(3)),))  # type: ignore[arg-type]
        assert tensor.shape == (3,)
        assert type(tensor.shape[0]) is int

    @pytest.mark.parametrize(
        ("written", "kept"),
        [
            ((576, 49152, 1, 1), (576, 49152)),
            ((576, 1, 1, 1), (576,)),
            ((1, 1), (1,)),
            ((), (1,)),
            ((576, 1, 3), (576, 1, 3)),
            ((576, 0, 1), (576, 0)),
        ],
    )
    def test_lengths_of_1_at_the_end_are_dropped_as_ggml_drops_them(
        self, written: tuple[int, ...], kept: tuple[int, ...]
    ) -> None:
        assert Tensor("F32", written).shape == kept
        assert Tensor("F32", written) == Tensor("F32", kept)

    def test_tensors_with_the_same_type_and_shape_are_equal(self) -> None:
        read = Tensor("Q4_K", (256, _Index(2)))  # type: ignore[arg-type]
        assert read == Tensor("Q4_K", (256, 2))
        assert hash(read) == hash(Tensor("Q4_K", (256, 2)))

    def test_a_tensor_cannot_be_changed(self) -> None:
        tensor = Tensor("F32", (4,))
        with pytest.raises(AttributeError):
            tensor.type = "F16"  # type: ignore[misc]


class TestRefused:
    @pytest.mark.parametrize(
        ("kind", "message"),
        [
            (None, "the type must be a str such as 'Q4_K', not None"),
            (12, "the type must be a str such as 'Q4_K', not int"),
        ],
    )
    def test_a_type_that_is_not_a_str(self, kind: object, message: str) -> None:
        with pytest.raises(TypeError) as error:
            Tensor(kind, (4,))  # type: ignore[arg-type]
        assert str(error.value) == message

    @pytest.mark.parametrize(
        ("kind", "message"),
        [
            ("q4_K", "'q4_K' is not a tensor type llama.cpp knows"),
            ("IQ4_NL_4_4", "'IQ4_NL_4_4' is not a tensor type llama.cpp knows"),
            ("Q" * 100, "'QQQQQQQ…QQQQQQQ' (102 characters) is not a tensor type llama.cpp knows"),
        ],
    )
    def test_a_type_llama_cpp_does_not_know(self, kind: str, message: str) -> None:
        with pytest.raises(InvalidTensorError) as error:
            Tensor(kind, (4,))
        assert str(error.value) == message

    @pytest.mark.parametrize(
        ("shape", "message"),
        [
            ([4, 2], "the shape must be a tuple, not list"),
            ((1, 2, 3, 4, 5), "the shape has 5 dimensions, more than the 4 a tensor can have"),
        ],
    )
    def test_a_shape_that_is_not_one(self, shape: Any, message: str) -> None:
        error_type = TypeError if isinstance(shape, list) else InvalidTensorError
        with pytest.raises(error_type) as error:
            Tensor("F32", shape)
        assert str(error.value) == message

    @pytest.mark.parametrize(
        ("length", "name"),
        [
            (True, "bool"),
            (4.0, "float"),
            ("4", "str"),
            (None, "None"),
            (_RefusingIndex(), "_RefusingIndex"),
            (_Index(4.0), "_Index"),
        ],
    )
    def test_a_length_that_is_not_a_whole_number(self, length: object, name: str) -> None:
        with pytest.raises(TypeError) as error:
            Tensor("F32", (4, length))  # type: ignore[arg-type]
        assert str(error.value) == f"length 1 of the shape is a {name}, not a whole number"

    @pytest.mark.parametrize(
        ("length", "written"),
        [(-1, "-1"), (-(10**5000), "-10000000…00000000 (5001 digits)")],
        ids=["minus one", "minus a number of 5001 digits"],
    )
    def test_a_negative_length(self, length: int, written: str) -> None:
        with pytest.raises(InvalidTensorError) as error:
            Tensor("F32", (length,))
        assert str(error.value) == f"length 0 of the shape is {written}, below 0"

    @pytest.mark.parametrize(
        ("kind", "row", "message"),
        [
            ("Q4_K", 896, "a row of 896 weights is not whole blocks of 256, as Q4_K keeps them"),
            ("Q8_0", 1, "a row of 1 weight is not whole blocks of 32, as Q8_0 keeps them"),
        ],
    )
    def test_a_row_that_is_not_whole_blocks(self, kind: str, row: int, message: str) -> None:
        with pytest.raises(InvalidTensorError) as error:
            Tensor(kind, (row, 2))
        assert str(error.value) == message
