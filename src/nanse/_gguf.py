"""Reading the tensors of a GGUF file from its header, as llama.cpp reads them."""

from __future__ import annotations

import math
import os
from typing import BinaryIO

from nanse._errors import InvalidFileError
from nanse._files import opened
from nanse._ggml import LLAMA_CPP, REMOVED, TYPES
from nanse._messages import amount, number, shown
from nanse._tensor import MOST_DIMENSIONS, Tensor

# The checks below are those of llama.cpp's ggml/src/gguf.cpp and its model loader, at
# the commit in _ggml.LLAMA_CPP, unless a comment says otherwise.

_MAGIC = b"GGUF"
# llama.cpp reads versions 2 and 3, which lay a file out the same way, and no longer 1.
_OLDEST_VERSION = 2
_NEWEST_VERSION = 3
# A version written by a machine of the other byte order comes with its low 16 bits zero.
_OTHER_BYTE_ORDER = 0xFFFF
# llama.cpp takes a key of up to 1 GiB. Nanse keeps every key to tell a repeated one, so
# it holds keys to the 65,535 bytes GGUF's description allows, and a damaged length cannot
# fill the memory. A tensor's name is kept to 63 bytes: llama.cpp ends it with a zero, in
# 64.
_LONGEST_KEY = 65_535
_LONGEST_TENSOR_NAME = 63
# The longest text in a value, and the most values in an array, that llama.cpp reads.
_LONGEST_TEXT = 1 << 30
_MOST_IN_ARRAY = 1 << 30
# A dimension, and the weights of a tensor, are signed 64-bit numbers in llama.cpp.
_LARGEST = 2**63 - 1
_ALIGNMENT_KEY = b"general.alignment"
_DEFAULT_ALIGNMENT = 32

# Metadata values, by the number GGUF gives their type: the size of each fixed-size one.
_FIXED_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_UINT32 = 4
_TEXT = 8
_ARRAY = 9
# A text takes at least the 8 bytes of its length.
_SMALLEST_TEXT = 8
# The fewest bytes a metadata entry takes (a key's length, a key of 1 byte, a type and a
# byte of value), and a tensor's description (a name's length, the number of dimensions,
# a type and an offset).
_SMALLEST_ENTRY = 8 + 1 + 4 + 1
_SMALLEST_TENSOR = 8 + 4 + 4 + 8


def read_gguf(path: str | os.PathLike[str]) -> dict[str, Tensor]:
    """Read the type and shape of every tensor in a GGUF file, from its header alone.

    The tensors come in the order the header gives them. Only the header is read, never
    the weights, so a file of many gigabytes is read in a moment. A file is read if
    llama.cpp would load it as far as its header and layout go: versions 2 and 3 of GGUF,
    in this machine's byte order, every tensor of a type llama.cpp knows, each tensor
    where llama.cpp expects it, and all of them inside the file. Nanse is stricter
    in two ways: a metadata key may have at most 65,535 bytes, as GGUF's description says,
    where llama.cpp takes up to 1 GiB; and a tensor's name must be UTF-8 text, as it is
    given back as a str, where llama.cpp takes any bytes. What the tensors hold, and the
    metadata, are not checked.

    Raises:
        InvalidFileError: The file is damaged, is not GGUF, or is one llama.cpp does not
            load, such as one with a type it has removed. A file that changes while it is
            read, as far as its size and times show, is refused too, and so is a path that
            leads to anything but a regular file, such as a pipe.
        OSError: The path cannot be opened as a file at all.

    Example:
        >>> import struct, tempfile
        >>> def text(value):
        ...     return struct.pack("<Q", len(value)) + value
        >>> header = b"GGUF" + struct.pack("<IQQ", 3, 1, 0)
        >>> # One tensor: 2 dimensions, 256 by 3, of type 12 (Q4_K), at byte 0 of the data.
        >>> header += text(b"blk.0.ffn_up.weight") + struct.pack("<IQQIQ", 2, 256, 3, 12, 0)
        >>> padding = bytes(-len(header) % 32)
        >>> with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as file:
        ...     _ = file.write(header + padding + bytes(3 * 144))
        >>> read_gguf(file.name)
        {'blk.0.ffn_up.weight': Tensor(type='Q4_K', shape=(256, 3))}
        >>> import os; os.remove(file.name)

    """
    with opened(path) as (file, size):
        header = _Header(file, size)
        _check_start(header)
        tensor_count = header.number(8)
        entry_count = header.number(8)
        _refuse_more_than_fits(
            entry_count, _SMALLEST_ENTRY, ("metadata entry", "metadata entries"), header
        )
        alignment = _read_metadata(header, entry_count)
        _refuse_more_than_fits(tensor_count, _SMALLEST_TENSOR, ("tensor", "tensors"), header)
        tensors = _read_tensors(header, tensor_count)
        _check_layout(tensors, _padded(file.tell(), alignment), alignment, size)
        return {name: tensor for name, tensor, _ in tensors}


class _Header:
    """The header of an open GGUF file, read in order, never past the end of the file."""

    def __init__(self, file: BinaryIO, size: int) -> None:
        # The file was just opened, so all of it is left to read.
        self._file = file
        self.left = size

    def _use(self, count: int) -> None:
        """Count the next `count` bytes as read, if the file has that many left."""
        if count > self.left:
            msg = "the file ended inside its header"
            raise InvalidFileError(msg)
        self.left -= count

    def take(self, count: int) -> bytes:
        """Read the next `count` bytes."""
        self._use(count)
        taken = self._file.read(count)
        # The file can lose bytes after it was measured.
        if len(taken) < count:
            msg = "the file ended inside its header"
            raise InvalidFileError(msg)
        return taken

    def skip(self, count: int) -> None:
        """Pass over the next `count` bytes without reading them."""
        self._use(count)
        self._file.seek(count, os.SEEK_CUR)

    def number(self, size: int) -> int:
        """Read an unsigned whole number of `size` bytes, little-endian."""
        return int.from_bytes(self.take(size), "little")

    def text(self, longest: int, what: str) -> bytes:
        """Read a key or a tensor's name: bytes with no zero byte, at most `longest` of them.

        The length is checked before the text is read, so a damaged length cannot fill
        the memory.
        """
        length = self.number(8)
        if length > longest:
            msg = f"the header has {what} of {amount(length, 'byte')}, more than {longest}"
            raise InvalidFileError(msg)
        raw = self.take(length)
        # llama.cpp ends keys and names with a zero, so one inside would cut them short.
        if b"\0" in raw:
            msg = f"the header has {what} with a zero byte in it"
            raise InvalidFileError(msg)
        return raw

    def name(self, longest: int, what: str) -> str:
        """Read a tensor's name, which must also be UTF-8, as it is given back as a str."""
        try:
            return self.text(longest, what).decode()
        except UnicodeDecodeError:
            msg = f"the header has {what} that is not UTF-8 text"
            raise InvalidFileError(msg) from None


def _check_start(header: _Header) -> None:
    """Check that the file begins as GGUF does, in a version llama.cpp reads."""
    if header.left < len(_MAGIC) or header.take(len(_MAGIC)) != _MAGIC:
        msg = "the file does not begin with GGUF"
        raise InvalidFileError(msg)
    version = header.number(4)
    if version and not version & _OTHER_BYTE_ORDER:
        msg = "the file was written in the other byte order, which llama.cpp does not read"
        raise InvalidFileError(msg)
    if not _OLDEST_VERSION <= version <= _NEWEST_VERSION:
        msg = (
            f"the file is GGUF version {version}, and llama.cpp reads versions"
            f" {_OLDEST_VERSION} and {_NEWEST_VERSION}"
        )
        raise InvalidFileError(msg)


def _refuse_more_than_fits(
    count: int, smallest: int, what: tuple[str, str], header: _Header
) -> None:
    """Refuse a count of entries that the rest of the file is too short to hold.

    Checking it first stops a damaged count from running a loop billions of times.
    """
    if count * smallest > header.left:
        msg = f"the header claims {amount(count, *what)}, more than the file can hold"
        raise InvalidFileError(msg)


def _read_metadata(header: _Header, count: int) -> int:
    """Pass over the metadata, checking its form, and return the alignment it sets."""
    alignment = _DEFAULT_ALIGNMENT
    keys: set[bytes] = set()
    for _ in range(count):
        # Keys are compared as the bytes they are, as llama.cpp compares them.
        key = header.text(_LONGEST_KEY, "a key")
        if not key:
            msg = "the header has an empty metadata key"
            raise InvalidFileError(msg)
        if key in keys:
            msg = f"the header has the metadata key {_shown_key(key)} twice"
            raise InvalidFileError(msg)
        keys.add(key)
        kind = header.number(4)
        if key == _ALIGNMENT_KEY:
            alignment = _alignment(header, kind)
        else:
            _skip_value(header, _shown_key(key), kind)
    return alignment


def _shown_key(key: bytes) -> str:
    """Show a key in a message: as text if it is UTF-8, else as the bytes it is."""
    try:
        return shown(key.decode())
    except UnicodeDecodeError:
        return shown(key)


def _alignment(header: _Header, kind: int) -> int:
    """Read the alignment of the data: a 32-bit unsigned power of 2."""
    if kind != _UINT32:
        msg = "general.alignment is not a 32-bit unsigned number"
        raise InvalidFileError(msg)
    alignment = header.number(4)
    if alignment == 0 or alignment & (alignment - 1):
        msg = f"general.alignment is {alignment}, not a power of 2"
        raise InvalidFileError(msg)
    return alignment


def _skip_value(header: _Header, key: str, kind: int) -> None:
    """Pass over one metadata value, checking only its form; `key` is shown for messages.

    An array holds numbers or texts, never arrays: GGUF's description allows arrays of
    arrays, but llama.cpp refuses them. Texts are passed over without being decoded. A
    value that runs past the end of the file is refused where its bytes are counted, as
    every part of the header is; the number of texts in an array is checked before, so
    that a damaged number cannot run a long loop.
    """
    count = 1
    if kind == _ARRAY:
        kind = header.number(4)
        count = header.number(8)
        if kind == _ARRAY:
            msg = f"metadata {key} is an array of arrays, which llama.cpp does not load"
            raise InvalidFileError(msg)
        if count > _MOST_IN_ARRAY:
            msg = (
                f"metadata {key} has an array of {amount(count, 'value')},"
                f" more than the {_MOST_IN_ARRAY} llama.cpp reads"
            )
            raise InvalidFileError(msg)
        if kind == _TEXT and count * _SMALLEST_TEXT > header.left:
            msg = f"metadata {key} has an array longer than the rest of the file"
            raise InvalidFileError(msg)
    if kind == _TEXT:
        for _ in range(count):
            length = header.number(8)
            if length > _LONGEST_TEXT:
                msg = (
                    f"metadata {key} has a text of {amount(length, 'byte')},"
                    f" more than the {_LONGEST_TEXT} llama.cpp reads"
                )
                raise InvalidFileError(msg)
            header.skip(length)
    elif kind in _FIXED_SIZE:
        header.skip(count * _FIXED_SIZE[kind])
    else:
        msg = f"metadata {key} has a value of unknown type {kind}"
        raise InvalidFileError(msg)


def _read_tensors(header: _Header, count: int) -> list[tuple[str, Tensor, int]]:
    """Read every tensor's name, type, shape and offset, in the order the header gives them."""
    tensors: list[tuple[str, Tensor, int]] = []
    names: set[str] = set()
    for _ in range(count):
        name = header.name(_LONGEST_TENSOR_NAME, "a tensor name")
        if name in names:
            msg = f"the header names tensor {shown(name)} twice"
            raise InvalidFileError(msg)
        names.add(name)
        dimensions = header.number(4)
        if dimensions > MOST_DIMENSIONS:
            msg = (
                f"tensor {shown(name)} has {dimensions} dimensions,"
                f" more than the {MOST_DIMENSIONS} llama.cpp allows"
            )
            raise InvalidFileError(msg)
        shape = tuple(header.number(8) for _ in range(dimensions))
        kind = header.number(4)
        offset = header.number(8)
        tensors.append((name, _described(name, shape, kind), offset))
    return tensors


def _described(name: str, shape: tuple[int, ...], kind: int) -> Tensor:
    """Check a tensor's shape and type as llama.cpp does, and make the Tensor."""
    if any(length > _LARGEST for length in shape):
        msg = f"tensor {shown(name)} has a dimension of 2**63 or more"
        raise InvalidFileError(msg)
    # llama.cpp multiplies the first length by every later one above 1, so a zero after
    # the first does not hide an overflow.
    if shape and shape[0] * math.prod(max(length, 1) for length in shape[1:]) > _LARGEST:
        msg = f"tensor {shown(name)} has a shape whose weights pass 2**63 - 1"
        raise InvalidFileError(msg)
    if kind in REMOVED:
        msg = (
            f"tensor {shown(name)} has type {kind}, which llama.cpp gave to"
            f" {REMOVED[kind]} and no longer loads"
        )
        raise InvalidFileError(msg)
    if kind not in TYPES:
        msg = (
            f"tensor {shown(name)} has type {kind}, which llama.cpp"
            f" at {LLAMA_CPP[:9]} does not know"
        )
        raise InvalidFileError(msg)
    known = TYPES[kind]
    # A tensor of no dimensions has rows of 1 weight, as llama.cpp gives it lengths of 1.
    row = shape[0] if shape else 1
    if row % known.block:
        msg = (
            f"tensor {shown(name)} has rows of {amount(row, 'weight')},"
            f" not whole blocks of {known.block}, as {known.name} keeps them"
        )
        raise InvalidFileError(msg)
    return Tensor(known.name, shape)


def _padded(place: int, alignment: int) -> int:
    """Round `place` up to a multiple of `alignment`."""
    return -(-place // alignment) * alignment


def _check_layout(
    tensors: list[tuple[str, Tensor, int]], start: int, alignment: int, size: int
) -> None:
    """Check that each tensor lies where llama.cpp expects it, inside the file.

    The data starts at `start`, the end of the header padded to the alignment. The first
    tensor lies at the start of the data and each next one right after the one before it,
    padded to the alignment. Bytes after the last tensor are not checked.
    """
    if tensors and start > size:
        msg = "the file ended before its data began"
        raise InvalidFileError(msg)
    expected = 0
    for name, tensor, offset in tensors:
        if offset != expected:
            msg = (
                f"tensor {shown(name)} begins at byte {number(offset)} of the data,"
                f" where llama.cpp expects byte {number(expected)}"
            )
            raise InvalidFileError(msg)
        if start + offset + tensor.size > size:
            msg = f"tensor {shown(name)} reaches beyond the end of the file"
            raise InvalidFileError(msg)
        expected = _padded(offset + tensor.size, alignment)
