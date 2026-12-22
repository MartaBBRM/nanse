"""Words for messages: what the caller gave, written short, and how many of a thing."""


def shown(text: str) -> str:
    """Show a name, a key or a type's name in a message, quoted, and cut short if it is long."""
    raise NotImplementedError


def type_name(value: object) -> str:
    """Name the type of a value for a message, short: the caller names their classes."""
    raise NotImplementedError


def number(value: int) -> str:
    """Write a whole number of any size: as it is if short, else by its ends and digits."""
    raise NotImplementedError


def amount(count: int, unit: str, units: str | None = None) -> str:
    """Write a number of things for a message: 1 byte, 2 bytes, 1 entry, 2 entries."""
    raise NotImplementedError
