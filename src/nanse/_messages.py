"""Words for messages: what the caller gave, written short, and how many of a thing."""

# Anything the caller or a file gave is written as given up to this length, and cut past
# it: a message stays short, and Python will not write out an int of more than 4300 digits.
_LONGEST_AS_GIVEN = 40
# How many characters or digits are kept from each end of what is cut.
_KEPT = 8
# log10(2), for a first guess at the number of digits from the number of bits.
_DIGITS_A_BIT = 0.30102999566398120


def shown(text: str | bytes) -> str:
    """Show a name, a key or a type's name in a message, quoted, and cut short if it is long."""
    return _short(repr(text))


def type_name(value: object) -> str:
    """Name the type of a value for a message, short: the caller names their classes.

    None says what it is on its own, so it is named None rather than NoneType.
    """
    if value is None:
        return "None"
    return _short(type(value).__name__)


def number(value: int) -> str:
    """Write a whole number of any size: as it is if short, else by its ends and digits."""
    if value < 0:
        return "-" + number(-value)
    if value < 10 ** (2 * _KEPT):
        return f"{value}"
    # The guess is the number of digits or one less.
    digits = int(value.bit_length() * _DIGITS_A_BIT)
    if value >= 10**digits:
        digits += 1
    first = value // 10 ** (digits - _KEPT)
    last = value % 10**_KEPT
    return f"{first}…{last:0{_KEPT}d} ({digits} digits)"


def amount(count: int, unit: str, units: str | None = None) -> str:
    """Write a number of things for a message: 1 byte, 2 bytes, 1 entry, 2 entries.

    `units` is the plural, if it is not `unit` with an s.
    """
    if count == 1:
        return f"1 {unit}"
    return f"{number(count)} {units or unit + 's'}"


def _short(text: str) -> str:
    """Keep text of at most 40 characters, and cut longer text to its ends and length."""
    if len(text) <= _LONGEST_AS_GIVEN:
        return text
    return f"{text[:_KEPT]}…{text[-_KEPT:]} ({len(text)} characters)"
