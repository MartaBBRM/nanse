"""Reading the tensors of a GGUF file from its header, as llama.cpp reads them."""

from __future__ import annotations

import math
import os
import stat
from typing import BinaryIO

from nanse._errors import InvalidFileError, NanseError
from nanse._ggml import LLAMA_CPP, REMOVED, TYPES
from nanse._messages import amount, number, shown
from nanse._tensor import MOST_DIMENSIONS, MOST_WEIGHTS, Tensor

# Limits and checks follow llama.cpp's gguf.cpp and model loader at _ggml.LLAMA_CPP.

_MAGIC = b"GGUF"
_OLDEST_VERSION = 2
_NEWEST_VERSION = 3
# A file from a machine of the other byte order reads as a version with low 16 bits zero.
_OTHER_BYTE_ORDER = 0xFFFF
# llama.cpp takes keys of up to 1 GiB; GGUF's own limit keeps a damaged length from
# filling the memory. Names end with a zero in llama.cpp's 64 bytes.
_LONGEST_KEY = 65_535
_LONGEST_TENSOR_NAME = 63
_LONGEST_TEXT = 1 << 30
_MOST_IN_ARRAY = 1 << 30
_ALIGNMENT_KEY = b"general.alignment"
_DEFAULT_ALIGNMENT = 32

# Metadata value types by number, with the size of the fixed-size ones.
_FIXED_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_UINT32 = 4
_TEXT = 8
_ARRAY = 9
# The fewest bytes a text, a metadata entry and a tensor's description can take.
_SMALLEST_TEXT = 8
_SMALLEST_ENTRY = 8 + 1 + 4 + 1
_SMALLEST_TENSOR = 8 + 4 + 4 + 8
# Opening a named pipe with this flag does not wait for a writer; Windows has no such flag.
_WITHOUT_WAITING = getattr(os, "O_NONBLOCK", 0)


def read_gguf(path: str | os.PathLike[str]) -> dict[str, Tensor]:
    """Read the type and shape of every tensor in a GGUF file, in header order.

    Only the header is read. Its form and the layout of the data are checked as llama.cpp
    checks them on load, except that keys may have at most 65,535 bytes and tensor names
    must be UTF-8; what the metadata and the weights say is not checked.

    Raises:
        InvalidFileError: The file is damaged, is not a regular file, changed while it
            was read, or has a header or layout llama.cpp would not load.
        OSError: The path cannot be opened.

    Example:
        >>> import struct, tempfile
        >>> name = b"blk.0.ffn_up.weight"
        >>> header = b"GGUF" + struct.pack("<IQQQ", 3, 1, 0, len(name)) + name
        >>> header += struct.pack("<IQQIQ", 2, 256, 3, 12, 0)  # 256 x 3, Q4_K, offset 0
        >>> with tempfile.NamedTemporaryFile(delete=False) as file:
        ...     _ = file.write(header + bytes(-len(header) % 32 + 3 * 144))
        >>> read_gguf(file.name)
        {'blk.0.ffn_up.weight': Tensor(type='Q4_K', shape=(256, 3))}
        >>> import os; os.remove(file.name)
    """
    with open(path, "rb", opener=_without_waiting) as file:
        found = os.fstat(file.fileno())
        if not stat.S_ISREG(found.st_mode):
            msg = "the path does not lead to a regular file"
            raise InvalidFileError(msg)
        # A header holds the tokenizer, megabytes read piece by piece; a file rewritten
        # meanwhile could give a header of two versions that passes every check.
        try:
            tensors = _read(file, found.st_size)
        except NanseError:
            _refuse_if_changed(file, found)
            raise
        _refuse_if_changed(file, found)
        return tensors


def _read(file: BinaryIO, size: int) -> dict[str, Tensor]:
    """Read the header of an open file of `size` bytes."""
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


def _refuse_if_changed(file: BinaryIO, opened: os.stat_result) -> None:
    """Refuse a file that is no longer the version that was opened."""
    if _version(os.fstat(file.fileno())) != _version(opened):
        msg = "the file changed while it was read"
        raise InvalidFileError(msg)


def _version(found: os.stat_result) -> tuple[int, int, int]:
    """Tell versions of a file apart: ctime moves with any change, even one hiding a write.

    A write in the same tick of a coarse clock as the change before it, keeping the size,
    can go unseen; on Windows ctime is when the file was made.
    """
    return found.st_size, found.st_mtime_ns, found.st_ctime_ns


def _without_waiting(path: str, flags: int) -> int:
    """Open a file without waiting for a writer, should it be a named pipe."""
    return os.open(path, flags | _WITHOUT_WAITING)


class _Header:
    """The header of an open GGUF file, read in order, never past the end of the file."""

    def __init__(self, file: BinaryIO, size: int) -> None:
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
        """Read a key or a name: at most `longest` bytes, none of them zero."""
        length = self.number(8)
        if length > longest:
            msg = f"the header has {what} of {amount(length, 'byte')}, more than {longest}"
            raise InvalidFileError(msg)
        raw = self.take(length)
        if b"\0" in raw:
            msg = f"the header has {what} with a zero byte in it"
            raise InvalidFileError(msg)
        return raw

    def name(self, longest: int, what: str) -> str:
        """Read a tensor's name, which must be UTF-8 to be given back as a str."""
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
    """Refuse a count the rest of the file cannot hold, before a loop runs that many times."""
    if count * smallest > header.left:
        msg = f"the header claims {amount(count, *what)}, more than the file can hold"
        raise InvalidFileError(msg)


def _read_metadata(header: _Header, count: int) -> int:
    """Pass over the metadata, checking its form, and return the alignment it sets."""
    alignment = _DEFAULT_ALIGNMENT
    keys: set[bytes] = set()
    for _ in range(count):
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
    """Pass over one metadata value, checking its form; `key` is as shown in messages."""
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
    """Read each tensor's name, Tensor and offset, in header order."""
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
    if any(length > MOST_WEIGHTS for length in shape):
        msg = f"tensor {shown(name)} has a dimension of 2**63 or more"
        raise InvalidFileError(msg)
    # As in llama.cpp, a zero after the first length does not hide an overflow.
    if shape and shape[0] * math.prod(max(length, 1) for length in shape[1:]) > MOST_WEIGHTS:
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
    # Lengths not written are 1.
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
    """Check that the tensors follow one another from `start`, padded, inside the file."""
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
