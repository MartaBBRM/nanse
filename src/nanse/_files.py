"""Opening a model file to read: a regular file, refused if it changes while it is read."""

from __future__ import annotations

import os
import stat
from contextlib import contextmanager
from typing import TYPE_CHECKING, BinaryIO

from nanse._errors import InvalidFileError, NanseError

if TYPE_CHECKING:
    from collections.abc import Iterator

# Opening with this flag does not wait for a writer to come to a named pipe. Windows has
# no such flag, and its named pipes do not live among the files.
_WITHOUT_WAITING = getattr(os, "O_NONBLOCK", 0)


@contextmanager
def opened(path: str | os.PathLike[str]) -> Iterator[tuple[BinaryIO, int]]:
    """Open a regular file for reading in binary, and give it with its size in bytes.

    Anything else, such as a pipe, is refused with InvalidFileError, and so is a file
    found changed once the reading is done. A path that cannot be opened as a file at
    all raises the usual OSError.
    """
    # open() keeps the file binary on every system; the opener only adds the flag.
    with open(path, "rb", opener=_without_waiting) as file:
        found = os.fstat(file.fileno())
        if not stat.S_ISREG(found.st_mode):
            msg = "the path does not lead to a regular file"
            raise InvalidFileError(msg)
        # A header read from a file written to while it was read would describe no version
        # of it, and nor would an error found in it; see _version for the changes refused.
        try:
            yield file, found.st_size
        except NanseError:
            _refuse_if_changed(file, found)
            raise
        _refuse_if_changed(file, found)


def _refuse_if_changed(file: BinaryIO, opened_as: os.stat_result) -> None:
    """Refuse a file that is no longer the version that was opened."""
    if _version(os.fstat(file.fileno())) != _version(opened_as):
        msg = "the file changed while it was read"
        raise InvalidFileError(msg)


def _version(found: os.stat_result) -> tuple[int, int, int]:
    """Tell versions of a file apart by its size and the times of its last changes.

    A write moves the time the data last changed. Every change the system notes for the
    file moves the time the file last changed, which nothing but the system sets, so a
    program that writes and puts the first time back is still seen. That second time also
    moves with new permissions, a link added or removed, or the file replaced or removed
    at its path: such a file may have been read whole, as one version, but it is refused
    too, as it is no longer the file at the path. A write that keeps the size, in the same
    tick of a coarse clock as the change before it, can go unseen, and on Windows the
    second time is when the file was made.
    """
    return found.st_size, found.st_mtime_ns, found.st_ctime_ns


def _without_waiting(path: str, flags: int) -> int:
    """Open a file without waiting, so a named pipe with no writer is not waited on.

    What was opened is checked afterwards, not what the path named a moment before, so
    there is no gap in which the path could be swapped for a pipe. That gap cannot be
    tested reliably, as it needs another process to win a race.
    """
    return os.open(path, flags | _WITHOUT_WAITING)
