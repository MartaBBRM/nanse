import pytest

from nanse._messages import amount, number, shown, type_name, written


@pytest.mark.parametrize(
    ("value", "written"),
    [
        (0, "0"),
        (-5, "-5"),
        (10**16 - 1, "9999999999999999"),
        (10**16, "10000000…00000000 (17 digits)"),
        (-(2**64), "-18446744…09551616 (20 digits)"),
        (10**5000 - 1, "99999999…99999999 (5000 digits)"),
    ],
    ids=["zero", "negative", "16 digits", "17 digits", "20 digits", "5000 digits"],
)
def test_a_number_is_written_whole_or_by_its_ends(value: int, written: str) -> None:
    assert number(value) == written


@pytest.mark.parametrize(
    ("count", "unit", "units", "written"),
    [
        (1, "byte", None, "1 byte"),
        (0, "byte", None, "0 bytes"),
        (2, "metadata entry", "metadata entries", "2 metadata entries"),
        (10**20, "byte", None, "10000000…00000000 (21 digits) bytes"),
    ],
)
def test_an_amount_is_singular_only_for_one(
    count: int, unit: str, units: str | None, written: str
) -> None:
    assert amount(count, unit, units) == written


def test_a_long_name_is_shown_by_its_ends() -> None:
    assert shown("a" * 38) == "'" + "a" * 38 + "'"
    assert shown("a" * 39) == "'aaaaaaa…aaaaaaa' (41 characters)"


def test_a_type_is_named_short() -> None:
    long_name = type("L" * 50, (), {})
    assert type_name(long_name()) == "LLLLLLLL…LLLLLLLL (50 characters)"
    assert type_name(None) == "None"
    assert type_name(1.5) == "float"


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (5, "5"),
        (10**5000, "10000000…00000000 (5001 digits)"),
        ("576", "'576'"),
        (2.5, "2.5"),
        (True, "True"),
        ("x" * 50, "'xxxxxxx…xxxxxxx' (52 characters)"),
    ],
    ids=["int", "huge int", "str", "float", "bool", "long str"],
)
@pytest.mark.xfail(strict=True, raises=NotImplementedError, reason="red: not built")
def test_a_value_is_written_short(value: object, text: str) -> None:
    assert written(value) == text
