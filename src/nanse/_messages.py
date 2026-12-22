"""Writing values in error messages, short."""

# Longer text is cut to its ends; Python will not even write an int of over 4300 digits.
_LONGEST_AS_GIVEN = 40
_KEPT = 8
# log10(2), to guess the digits of a number from its bits.
_DIGITS_A_BIT = 0.30102999566398120


def shown(text: str | bytes) -> str:
    """Quote a name or a key, cut short if long."""
    return _short(repr(text))


def written(value: object) -> str:
    """Write a value for a message, short; an int too long to write is cut by its digits."""
    if type(value) is int:
        return number(value)
    return _short(repr(value))


def type_name(value: object) -> str:
    """Name the type of a value, cut short if long; None is named None."""
    if value is None:
        return "None"
    return _short(type(value).__name__)


def number(value: int) -> str:
    """Write a whole number, or its ends and count of digits if long."""
    if value < 0:
        return "-" + number(-value)
    if value < 10 ** (2 * _KEPT):
        return f"{value}"
    # The guess may be one digit short.
    digits = int(value.bit_length() * _DIGITS_A_BIT)
    if value >= 10**digits:
        digits += 1
    first = value // 10 ** (digits - _KEPT)
    last = value % 10**_KEPT
    return f"{first}…{last:0{_KEPT}d} ({digits} digits)"


def amount(count: int, unit: str, units: str | None = None) -> str:
    """Write a count with its unit: 1 byte, 2 bytes; `units` is an irregular plural."""
    if count == 1:
        return f"1 {unit}"
    return f"{number(count)} {units or unit + 's'}"


def _short(text: str) -> str:
    """Cut text of over 40 characters to its ends and length."""
    if len(text) <= _LONGEST_AS_GIVEN:
        return text
    return f"{text[:_KEPT]}…{text[-_KEPT:]} ({len(text)} characters)"
