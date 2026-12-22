import io
import os
import struct
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from nanse import InvalidFileError, Tensor, read_gguf
from nanse._gguf import _check_start, _Header

_POSIX_ONLY = pytest.mark.skipif(sys.platform == "win32", reason="needs POSIX pipes")

# Tensor types by their numbers in ggml, with a block's weights and bytes.
_F32, _F16, _Q8_0, _Q4_K, _Q6_K, _PTQ1_0 = 0, 1, 8, 12, 14, 143
# Metadata value types by their numbers in GGUF.
_UINT8, _INT16, _UINT32, _FLOAT32, _BOOL, _TEXT, _ARRAY, _UINT64, _FLOAT64 = (
    0,
    3,
    4,
    6,
    7,
    8,
    9,
    10,
    12,
)


def _text(value: str | bytes) -> bytes:
    raw = value.encode() if isinstance(value, str) else value
    return struct.pack("<Q", len(raw)) + raw


def _entry(key: str | bytes, kind: int, value: bytes) -> bytes:
    return _text(key) + struct.pack("<I", kind) + value


def _array(kind: int, values: Sequence[bytes]) -> bytes:
    return struct.pack("<IQ", kind, len(values)) + b"".join(values)


def _tensor(name: str | bytes, shape: Sequence[int], kind: int, offset: int) -> bytes:
    dimensions = struct.pack("<I", len(shape)) + b"".join(struct.pack("<Q", n) for n in shape)
    return _text(name) + dimensions + struct.pack("<IQ", kind, offset)


def _gguf(
    tensors: Sequence[bytes],
    data: bytes = b"",
    *,
    entries: Sequence[bytes] = (),
    alignment: int = 32,
    version: int = 3,
) -> bytes:
    """Build a GGUF file: its start, metadata, tensors, padding up to the data, the data."""
    header = b"GGUF" + struct.pack("<IQQ", version, len(tensors), len(entries))
    header += b"".join(entries) + b"".join(tensors)
    return header + bytes(-len(header) % alignment) + data


def _write(path: Path, content: bytes) -> Path:
    path.write_bytes(content)
    return path


def _refused(path: Path, content: bytes) -> str:
    """Write a file and give the message it is refused with."""
    with pytest.raises(InvalidFileError) as error:
        read_gguf(_write(path, content))
    return str(error.value)


class TestRead:
    def test_tensors_come_with_their_types_and_shapes_in_the_header_order(
        self, tmp_path: Path
    ) -> None:
        content = _gguf(
            [
                _tensor("token_embd.weight", [256, 4], _Q6_K, 0),
                _tensor("output_norm.weight", [256], _F32, 864),
                _tensor("blk.0.ffn_up.weight", [256, 2], _Q4_K, 1888),
            ],
            bytes(864 + 1024 + 288),
        )
        tensors = read_gguf(_write(tmp_path / "model.gguf", content))
        assert tensors == {
            "token_embd.weight": Tensor("Q6_K", (256, 4)),
            "output_norm.weight": Tensor("F32", (256,)),
            "blk.0.ffn_up.weight": Tensor("Q4_K", (256, 2)),
        }
        assert list(tensors) == ["token_embd.weight", "output_norm.weight", "blk.0.ffn_up.weight"]

    def test_each_tensor_follows_the_last_padded_to_the_alignment(self, tmp_path: Path) -> None:
        # 3 weights of F32 take 12 bytes, padded to 32; 33 of Q8_0 are not whole blocks.
        content = _gguf(
            [_tensor("a", [3], _F32, 0), _tensor("b", [32], _Q8_0, 32)],
            bytes(32 + 34),
        )
        assert read_gguf(_write(tmp_path / "model.gguf", content)) == {
            "a": Tensor("F32", (3,)),
            "b": Tensor("Q8_0", (32,)),
        }

    def test_the_alignment_comes_from_the_metadata(self, tmp_path: Path) -> None:
        alignment = _entry("general.alignment", _UINT32, struct.pack("<I", 64))
        content = _gguf(
            [_tensor("a", [3], _F32, 0), _tensor("b", [1], _F32, 64)],
            bytes(68),
            entries=[alignment],
            alignment=64,
        )
        assert list(read_gguf(_write(tmp_path / "model.gguf", content))) == ["a", "b"]

    def test_every_kind_of_metadata_is_passed_over(self, tmp_path: Path) -> None:
        entries = [
            _entry("general.architecture", _TEXT, _text("llama")),
            _entry("u8", _UINT8, b"\x01"),
            _entry("i16", _INT16, b"\x01\x00"),
            _entry("f32", _FLOAT32, struct.pack("<f", 1.5)),
            _entry("flag", _BOOL, b"\x01"),
            _entry("u64", _UINT64, struct.pack("<Q", 2**64 - 1)),
            _entry("f64", _FLOAT64, struct.pack("<d", 0.5)),
            _entry("tokens", _ARRAY, _array(_TEXT, [_text("a"), _text("bc"), _text("")])),
            _entry("scores", _ARRAY, _array(_FLOAT32, [struct.pack("<f", 0.0)] * 3)),
            _entry("empty", _ARRAY, _array(_UINT32, [])),
        ]
        content = _gguf([_tensor("a", [2], _F16, 0)], bytes(4), entries=entries)
        assert read_gguf(_write(tmp_path / "model.gguf", content)) == {"a": Tensor("F16", (2,))}

    def test_version_2_is_read_as_version_3(self, tmp_path: Path) -> None:
        content = _gguf([_tensor("a", [2], _F16, 0)], bytes(4), version=2)
        assert read_gguf(_write(tmp_path / "model.gguf", content)) == {"a": Tensor("F16", (2,))}

    def test_a_file_of_no_tensors(self, tmp_path: Path) -> None:
        content = _gguf([], entries=[_entry("general.name", _TEXT, _text("vocab"))])
        assert read_gguf(_write(tmp_path / "vocab.gguf", content)) == {}

    def test_empty_tensors_take_no_bytes(self, tmp_path: Path) -> None:
        content = _gguf([_tensor("a", [256, 0], _Q4_K, 0), _tensor("b", [0], _F32, 0)])
        assert read_gguf(_write(tmp_path / "model.gguf", content)) == {
            "a": Tensor("Q4_K", (256, 0)),
            "b": Tensor("F32", (0,)),
        }

    def test_a_tensor_of_no_dimensions_holds_one_weight(self, tmp_path: Path) -> None:
        content = _gguf([_tensor("scale", [], _F32, 0)], bytes(4))
        assert read_gguf(_write(tmp_path / "model.gguf", content)) == {"scale": Tensor("F32", ())}

    def test_bytes_after_the_last_tensor_are_left_alone(self, tmp_path: Path) -> None:
        content = _gguf([_tensor("a", [2], _F16, 0)], bytes(4) + b"anything")
        assert read_gguf(_write(tmp_path / "model.gguf", content)) == {"a": Tensor("F16", (2,))}

    def test_names_of_the_longest_length_llama_cpp_keeps(self, tmp_path: Path) -> None:
        name = "n" * 63
        key = "k" * 65_535
        content = _gguf(
            [_tensor(name, [1], _F32, 0)],
            bytes(4),
            entries=[_entry(key, _UINT8, b"\x00")],
        )
        assert list(read_gguf(_write(tmp_path / "model.gguf", content))) == [name]

    def test_a_path_is_taken_as_a_str_too(self, tmp_path: Path) -> None:
        path = _write(tmp_path / "model.gguf", _gguf([_tensor("a", [1], _F32, 0)], bytes(4)))
        assert read_gguf(str(path)) == {"a": Tensor("F32", (1,))}


_TENSOR_TYPES = st.sampled_from(
    [("F32", _F32, 1), ("F16", _F16, 1), ("Q8_0", _Q8_0, 32), ("Q4_K", _Q4_K, 256)]
)


@given(
    described=st.lists(
        st.tuples(_TENSOR_TYPES, st.integers(0, 3), st.lists(st.integers(0, 3), max_size=3)),
        max_size=6,
    ),
    alignment=st.sampled_from([1, 8, 32, 64]),
)
def test_a_file_gives_back_the_tensors_written_to_it(
    described: list[tuple[tuple[str, int, int], int, list[int]]], alignment: int
) -> None:
    tensors, expected, offset = [], {}, 0
    for number, ((name, kind, block), blocks, rest) in enumerate(described):
        shape = [blocks * block, *rest]
        tensor = Tensor(name, tuple(shape))
        tensors.append(_tensor(f"t{number}", shape, kind, offset))
        expected[f"t{number}"] = tensor
        offset += -(-tensor.size // alignment) * alignment
    entries = [_entry("general.alignment", _UINT32, struct.pack("<I", alignment))]
    content = _gguf(tensors, bytes(offset), entries=entries, alignment=alignment)
    with _temporary(content) as path:
        assert read_gguf(path) == expected


@contextmanager
def _temporary(content: bytes) -> Iterator[Path]:
    """Write content to a file for one Hypothesis example, and remove it afterwards."""
    with tempfile.TemporaryDirectory() as folder:
        yield _write(Path(folder) / "model.gguf", content)


class TestRefusedStart:
    @pytest.mark.parametrize("content", [b"", b"GGU", b"GGML" + bytes(20)])
    def test_a_file_that_does_not_begin_with_gguf(self, tmp_path: Path, content: bytes) -> None:
        assert _refused(tmp_path / "model.gguf", content) == "the file does not begin with GGUF"

    @pytest.mark.parametrize("version", [0, 1, 4])
    def test_a_version_llama_cpp_does_not_read(self, tmp_path: Path, version: int) -> None:
        assert _refused(tmp_path / "model.gguf", _gguf([], version=version)) == (
            f"the file is GGUF version {version}, and llama.cpp reads versions 2 and 3"
        )

    @pytest.mark.parametrize("version", [3 << 24, 2 << 16])
    def test_a_file_in_the_other_byte_order(self, tmp_path: Path, version: int) -> None:
        assert _refused(tmp_path / "model.gguf", _gguf([], version=version)) == (
            "the file was written in the other byte order, which llama.cpp does not read"
        )

    @pytest.mark.parametrize(
        "content",
        [
            b"GGUF",
            b"GGUF\x03\x00",
            b"GGUF" + struct.pack("<IQ", 3, 0),
            b"GGUF"
            + struct.pack("<IQQ", 3, 0, 1)
            + _entry("general.name", _TEXT, _text("abc"))[:-1],
        ],
    )
    def test_a_header_cut_short(self, tmp_path: Path, content: bytes) -> None:
        assert _refused(tmp_path / "model.gguf", content) == "the file ended inside its header"

    @pytest.mark.parametrize(
        ("count", "left", "claimed"),
        [
            (2**64 - 1, 0, "18446744…09551615 (20 digits) metadata entries"),
            (1, 13, "1 metadata entry"),
            (2, 27, "2 metadata entries"),
        ],
    )
    def test_more_entries_than_the_file_can_hold(
        self, tmp_path: Path, count: int, left: int, claimed: str
    ) -> None:
        # An entry takes at least 14 bytes.
        content = b"GGUF" + struct.pack("<IQQ", 3, 0, count) + bytes(left)
        assert _refused(tmp_path / "model.gguf", content) == (
            f"the header claims {claimed}, more than the file can hold"
        )

    @pytest.mark.parametrize(
        ("count", "left", "claimed"),
        [(1, 23, "1 tensor"), (2, 47, "2 tensors")],
    )
    def test_more_tensors_than_the_file_can_hold(
        self, tmp_path: Path, count: int, left: int, claimed: str
    ) -> None:
        # A tensor's description takes at least 24 bytes.
        content = b"GGUF" + struct.pack("<IQQ", 3, count, 0) + bytes(left)
        assert _refused(tmp_path / "model.gguf", content) == (
            f"the header claims {claimed}, more than the file can hold"
        )

    def test_counts_the_file_can_hold_are_read_on(self, tmp_path: Path) -> None:
        # 14 bytes for an entry and 24 for a tensor are there, but not what they say.
        content = b"GGUF" + struct.pack("<IQQ", 3, 1, 1) + bytes(38)
        assert _refused(tmp_path / "model.gguf", content) == (
            "the header has an empty metadata key"
        )


class TestRefusedMetadata:
    @pytest.mark.parametrize(
        ("key", "message"),
        [
            (b"", "the header has an empty metadata key"),
            (b"a\0b", "the header has a key with a zero byte in it"),
            (b"k" * 65_536, "the header has a key of 65536 bytes, more than 65535"),
        ],
    )
    def test_a_key_llama_cpp_or_nanse_refuses(
        self, tmp_path: Path, key: bytes, message: str
    ) -> None:
        content = _gguf([], entries=[_entry(key, _UINT8, b"\x00")])
        assert _refused(tmp_path / "model.gguf", content) == message

    def test_a_key_that_is_not_utf_8_is_passed_over_as_llama_cpp_does(self, tmp_path: Path) -> None:
        content = _gguf(
            [_tensor("a", [1], _F32, 0)],
            bytes(4),
            entries=[_entry(b"caf\xe9", _UINT8, b"\x00"), _entry(b"\xff", _TEXT, _text("x"))],
        )
        assert read_gguf(_write(tmp_path / "model.gguf", content)) == {"a": Tensor("F32", (1,))}

    def test_a_key_that_is_not_utf_8_given_twice(self, tmp_path: Path) -> None:
        entry = _entry(b"caf\xe9", _UINT8, b"\x00")
        assert _refused(tmp_path / "model.gguf", _gguf([], entries=[entry, entry])) == (
            "the header has the metadata key b'caf\\xe9' twice"
        )

    def test_a_key_given_twice(self, tmp_path: Path) -> None:
        entry = _entry("general.name", _UINT8, b"\x00")
        assert _refused(tmp_path / "model.gguf", _gguf([], entries=[entry, entry])) == (
            "the header has the metadata key 'general.name' twice"
        )

    @pytest.mark.parametrize(
        ("value", "message"),
        [
            (
                struct.pack("<I", 13),
                "metadata 'key' has a value of unknown type 13",
            ),
            (
                struct.pack("<IIQ", _ARRAY, _ARRAY, 0),
                "metadata 'key' is an array of arrays, which llama.cpp does not load",
            ),
            (
                struct.pack("<IIQ", _ARRAY, _UINT8, 2**30 + 1),
                (
                    "metadata 'key' has an array of 1073741825 values,"
                    " more than the 1073741824 llama.cpp reads"
                ),
            ),
            (
                struct.pack("<IIQ", _ARRAY, _TEXT, 100),
                "metadata 'key' has an array longer than the rest of the file",
            ),
            (
                struct.pack("<IQ", _TEXT, 2**30 + 1),
                (
                    "metadata 'key' has a text of 1073741825 bytes,"
                    " more than the 1073741824 llama.cpp reads"
                ),
            ),
        ],
    )
    def test_a_value_llama_cpp_does_not_load(
        self, tmp_path: Path, value: bytes, message: str
    ) -> None:
        content = _gguf([], entries=[_text("key") + value + bytes(24)])
        assert _refused(tmp_path / "model.gguf", content) == message

    def test_the_longest_array_and_text_llama_cpp_reads_are_read_on(self, tmp_path: Path) -> None:
        for value in (
            struct.pack("<IIQ", _ARRAY, _UINT8, 2**30),
            struct.pack("<IQ", _TEXT, 2**30),
        ):
            content = _gguf([], entries=[_text("key") + value])
            assert _refused(tmp_path / "model.gguf", content) == (
                "the file ended inside its header"
            )

    def test_an_array_of_texts_that_just_fits(self, tmp_path: Path) -> None:
        texts = struct.pack("<IIQ", _ARRAY, _TEXT, 2) + _text("") + _text("")
        content = b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + _text("key") + texts
        assert read_gguf(_write(tmp_path / "model.gguf", content)) == {}

    def test_an_array_of_texts_that_runs_past_the_end(self, tmp_path: Path) -> None:
        texts = struct.pack("<IIQ", _ARRAY, _TEXT, 2) + _text("a") + struct.pack("<Q", 64)
        content = b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + _text("key") + texts + bytes(8)
        assert _refused(tmp_path / "model.gguf", content) == "the file ended inside its header"

    @pytest.mark.parametrize(
        ("value", "message"),
        [
            (struct.pack("<IQ", _UINT64, 32), "general.alignment is not a 32-bit unsigned number"),
            (
                struct.pack("<IIQ", _ARRAY, _UINT32, 1),
                "general.alignment is not a 32-bit unsigned number",
            ),
            (struct.pack("<II", _UINT32, 0), "general.alignment is 0, not a power of 2"),
            (struct.pack("<II", _UINT32, 48), "general.alignment is 48, not a power of 2"),
        ],
    )
    def test_an_alignment_llama_cpp_refuses(
        self, tmp_path: Path, value: bytes, message: str
    ) -> None:
        content = _gguf([], entries=[_text("general.alignment") + value + bytes(8)])
        assert _refused(tmp_path / "model.gguf", content) == message


class TestRefusedTensors:
    @pytest.mark.parametrize(
        ("name", "message"),
        [
            (b"n" * 64, "the header has a tensor name of 64 bytes, more than 63"),
            (b"a\0", "the header has a tensor name with a zero byte in it"),
            (b"\xc3", "the header has a tensor name that is not UTF-8 text"),
        ],
    )
    def test_a_name_llama_cpp_refuses(self, tmp_path: Path, name: bytes, message: str) -> None:
        content = _gguf([_tensor(name, [1], _F32, 0)], bytes(4))
        assert _refused(tmp_path / "model.gguf", content) == message

    @pytest.mark.parametrize("shape", [[2**63 - 1], [2**62, 1], [2**31, 2**32 - 1]])
    def test_the_largest_shapes_llama_cpp_reads_are_read_on(
        self, tmp_path: Path, shape: list[int]
    ) -> None:
        content = _gguf([_tensor("a", shape, _F32, 0)], bytes(64))
        assert _refused(tmp_path / "model.gguf", content) == (
            "tensor 'a' reaches beyond the end of the file"
        )

    def test_a_name_given_twice(self, tmp_path: Path) -> None:
        content = _gguf([_tensor("a", [1], _F32, 0), _tensor("a", [1], _F32, 32)], bytes(36))
        assert _refused(tmp_path / "model.gguf", content) == ("the header names tensor 'a' twice")

    @pytest.mark.parametrize(
        ("shape", "kind", "message"),
        [
            ([1] * 5, _F32, "tensor 'a' has 5 dimensions, more than the 4 llama.cpp allows"),
            ([2**63], _F32, "tensor 'a' has a dimension of 2**63 or more"),
            ([2**32, 2**31], _F32, "tensor 'a' has a shape whose weights pass 2**63 - 1"),
            (
                [2**40, 0, 2**40],
                _F32,
                "tensor 'a' has a shape whose weights pass 2**63 - 1",
            ),
            (
                [896, 2],
                _Q4_K,
                "tensor 'a' has rows of 896 weights, not whole blocks of 256, as Q4_K keeps them",
            ),
            (
                [1],
                _PTQ1_0 - 1,
                "tensor 'a' has type 142, which llama.cpp at 71cc0a444 does not know",
            ),
            ([1], 44, "tensor 'a' has type 44, which llama.cpp at 71cc0a444 does not know"),
            (
                [],
                _Q4_K,
                "tensor 'a' has rows of 1 weight, not whole blocks of 256, as Q4_K keeps them",
            ),
            (
                [1],
                2**32 - 1,
                "tensor 'a' has type 4294967295, which llama.cpp at 71cc0a444 does not know",
            ),
        ],
    )
    def test_a_tensor_llama_cpp_does_not_load(
        self, tmp_path: Path, shape: list[int], kind: int, message: str
    ) -> None:
        content = _gguf([_tensor("a", shape, kind, 0)], bytes(64))
        assert _refused(tmp_path / "model.gguf", content) == message

    @pytest.mark.parametrize(
        ("kind", "removed"),
        [
            (4, "Q4_2"),
            (5, "Q4_3"),
            (31, "Q4_0_4_4"),
            (32, "Q4_0_4_8"),
            (33, "Q4_0_8_8"),
            (36, "IQ4_NL_4_4"),
            (37, "IQ4_NL_4_8"),
            (38, "IQ4_NL_8_8"),
        ],
    )
    def test_a_type_llama_cpp_has_removed(self, tmp_path: Path, kind: int, removed: str) -> None:
        content = _gguf([_tensor("a", [32], kind, 0)], bytes(64))
        assert _refused(tmp_path / "model.gguf", content) == (
            f"tensor 'a' has type {kind}, which llama.cpp gave to {removed} and no longer loads"
        )

    def test_a_long_name_is_written_short(self, tmp_path: Path) -> None:
        name = "blk.0.attn_output_with_a_name_long_enough_to_be_cut.weight"
        content = _gguf([_tensor(name, [3], _Q8_0, 0)], bytes(64))
        assert _refused(tmp_path / "model.gguf", content) == (
            "tensor 'blk.0.a….weight' (60 characters) has rows of 3 weights,"
            " not whole blocks of 32, as Q8_0 keeps them"
        )


class TestRefusedLayout:
    @pytest.mark.parametrize(
        ("offsets", "message"),
        [
            ([32, 64], "tensor 'a' begins at byte 32 of the data, where llama.cpp expects byte 0"),
            ([0, 0], "tensor 'b' begins at byte 0 of the data, where llama.cpp expects byte 32"),
            ([0, 64], "tensor 'b' begins at byte 64 of the data, where llama.cpp expects byte 32"),
            ([0, 4], "tensor 'b' begins at byte 4 of the data, where llama.cpp expects byte 32"),
        ],
    )
    def test_a_tensor_where_llama_cpp_does_not_expect_it(
        self, tmp_path: Path, offsets: list[int], message: str
    ) -> None:
        first, second = offsets
        content = _gguf(
            [_tensor("a", [1], _F32, first), _tensor("b", [1], _F32, second)], bytes(128)
        )
        assert _refused(tmp_path / "model.gguf", content) == message

    def test_a_tensor_that_reaches_beyond_the_file(self, tmp_path: Path) -> None:
        content = _gguf([_tensor("a", [1], _F32, 0), _tensor("b", [2], _F32, 32)], bytes(39))
        assert _refused(tmp_path / "model.gguf", content) == (
            "tensor 'b' reaches beyond the end of the file"
        )

    def test_a_file_that_ends_before_its_data(self, tmp_path: Path) -> None:
        # The header takes 59 bytes, so the data would begin at byte 64.
        content = b"GGUF" + struct.pack("<IQQ", 3, 1, 0) + _tensor("a", [0], _F32, 0)
        assert _refused(tmp_path / "model.gguf", content) == "the file ended before its data began"

    def test_a_file_of_no_tensors_needs_no_data(self, tmp_path: Path) -> None:
        content = b"GGUF" + struct.pack("<IQQ", 3, 0, 0)
        assert read_gguf(_write(tmp_path / "model.gguf", content)) == {}


class TestFiles:
    @_POSIX_ONLY
    def test_a_pipe_is_refused_without_waiting_for_a_writer(self, tmp_path: Path) -> None:
        pipe = tmp_path / "model.gguf"
        os.mkfifo(pipe)
        with pytest.raises(InvalidFileError) as error:
            read_gguf(pipe)
        assert str(error.value) == "the path does not lead to a regular file"

    def test_a_missing_file_raises_the_usual_error(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            read_gguf(tmp_path / "missing.gguf")

    def test_a_file_that_loses_bytes_after_it_was_measured(self) -> None:
        # A file can shrink between being measured and being read.
        header = _Header(io.BytesIO(b"GGUF"), 8)
        with pytest.raises(InvalidFileError) as error:
            header.take(8)
        assert str(error.value) == "the file ended inside its header"

    @pytest.mark.parametrize(
        "change",
        [
            lambda path: path.write_bytes(path.read_bytes()),
            lambda path: path.chmod(0o600),
        ],
        ids=["written again", "permissions changed"],
    )
    def test_a_file_changed_while_it_is_read(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        change: Callable[[Path], object],
    ) -> None:
        path = _write(tmp_path / "model.gguf", _gguf([_tensor("a", [1], _F32, 0)], bytes(4)))
        _change_while_read(path, monkeypatch, lambda: change(path))
        assert _refused_as_is(path) == "the file changed while it was read"

    @pytest.mark.xfail(strict=True, raises=InvalidFileError, reason="red: finally")
    def test_an_interrupt_is_not_taken_for_a_change(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = _write(tmp_path / "model.gguf", _gguf([_tensor("a", [1], _F32, 0)], bytes(4)))

        def interrupted() -> None:
            path.chmod(0o600)
            raise KeyboardInterrupt

        _change_while_read(path, monkeypatch, interrupted)
        with pytest.raises(KeyboardInterrupt):
            read_gguf(path)

    def test_a_change_is_blamed_before_an_error_found_in_what_was_read(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = _write(tmp_path / "model.gguf", _gguf([_tensor("a", [3], _Q8_0, 0)], bytes(64)))
        _change_while_read(path, monkeypatch, lambda: path.chmod(0o600))
        assert _refused_as_is(path) == "the file changed while it was read"


def _refused_as_is(path: Path) -> str:
    """Read a file as it is and give the message it is refused with."""
    with pytest.raises(InvalidFileError) as error:
        read_gguf(path)
    return str(error.value)


def _change_while_read(
    path: Path, monkeypatch: pytest.MonkeyPatch, change: Callable[[], object]
) -> None:
    """Make a change to a file right after its start is checked, before the rest is read."""
    _after_the_next_tick(path)

    def checked_then_changed(header: _Header) -> None:
        _check_start(header)
        change()

    monkeypatch.setattr("nanse._gguf._check_start", checked_then_changed)


def _after_the_next_tick(path: Path) -> None:
    """Wait until the clock that stamps files has moved past the last change to `path`.

    A file system stamps times from a clock that can tick every few milliseconds, so a
    change in the same tick as the one before it leaves the times as they were. Past the
    tick, any change is sure to move them. The coarsest common clock, FAT's, ticks every
    two seconds; one that does not get there in three, as after the time was set back,
    fails the test rather than leaving it to hang.
    """
    stamp = path.with_name(path.name + ".tick")
    changed = path.stat().st_ctime_ns
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        stamp.write_bytes(b"")
        if stamp.stat().st_mtime_ns > changed:
            return
    pytest.fail("the clock that stamps files did not tick past the last change")
