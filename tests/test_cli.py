import json
import os
import runpy
import struct
import sys
from pathlib import Path

import pytest

from nanse import Architecture, Tensor, predict_legacy
from nanse._cli import _bits_per_weight, main

_MODELS = Path(__file__).parent / "data" / "models"


def _run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    status = main(list(argv))
    out, err = capsys.readouterr()
    return status, out, err


def _model_folder(folder: Path, name: str, *, index: bool) -> Path:
    """Write a model's config.json, and its safetensors index if asked, as downloaded."""
    model = json.loads((_MODELS / f"{name}.json").read_text())
    (folder / "config.json").write_text(json.dumps(model["config"]))
    if index:
        index_file = folder / "model.safetensors.index.json"
        index_file.write_text(json.dumps({"metadata": {}, "weight_map": model["weight_map"]}))
    return folder / "config.json"


def _gguf(folder: Path) -> Path:
    """Write a GGUF file of two tensors: 256 by 2 weights in Q4_K, then 4 in F32."""

    def text(value: bytes) -> bytes:
        return struct.pack("<Q", len(value)) + value

    header = b"GGUF" + struct.pack("<IQQ", 3, 2, 0)
    header += text(b"a") + struct.pack("<IQQIQ", 2, 256, 2, 12, 0)
    header += text(b"b") + struct.pack("<IQIQ", 1, 4, 0, 288)
    path = folder / "model.gguf"
    path.write_bytes(header + bytes(-len(header) % 32 + 288 + 16))
    return path


class TestRead:
    def test_the_tensors_of_a_file_by_type(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert _run(capsys, "read", str(_gguf(tmp_path))) == (
            0,
            (
                "type   tensors  weights  bytes\n"
                "Q4_K         1      512    288\n"
                "F32          1        4     16\n"
                "total        2      516    304\n"
                "4.713 bits per weight\n"
            ),
            "",
        )

    def test_the_tensors_of_a_file_as_json(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        status, out, _ = _run(capsys, "read", str(_gguf(tmp_path)), "--json")
        assert status == 0
        assert json.loads(out) == {
            "size": 304,
            "weights": 516,
            "by_type": {
                "Q4_K": {"tensors": 1, "weights": 512, "bytes": 288},
                "F32": {"tensors": 1, "weights": 4, "bytes": 16},
            },
            "tensors": {
                "a": {"type": "Q4_K", "shape": [256, 2]},
                "b": {"type": "F32", "shape": [4]},
            },
        }

    def test_types_of_as_many_bytes_come_by_name(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # 4 weights in I32 and 8 in F16 take 16 bytes each.
        header = b"GGUF" + struct.pack("<IQQ", 3, 2, 0)
        header += struct.pack("<Q", 1) + b"a" + struct.pack("<IQIQ", 1, 4, 26, 0)
        header += struct.pack("<Q", 1) + b"b" + struct.pack("<IQIQ", 1, 8, 1, 32)
        path = tmp_path / "model.gguf"
        path.write_bytes(header + bytes(-len(header) % 32 + 48))
        status, out, _ = _run(capsys, "read", str(path), "--json")
        assert status == 0
        assert list(json.loads(out)["by_type"]) == ["F16", "I32"]

    def test_a_file_of_no_tensors_has_no_bits_per_weight(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        path = tmp_path / "vocab.gguf"
        path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 0))
        assert _run(capsys, "read", str(path)) == (
            0,
            "type   tensors  weights  bytes\ntotal        0        0      0\n",
            "",
        )


class TestPredict:
    def test_a_file_from_a_config(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        config = _model_folder(tmp_path, "Qwen3-0.6B", index=False)
        assert _run(capsys, "predict", str(config), "Q4_K_M") == (
            0,
            (
                "type   tensors      weights        bytes\n"
                "Q4_K       168  381,681,664  214,695,936\n"
                "Q6_K        29  214,302,720  175,795,200\n"
                "F32        113       65,536      262,144\n"
                "total      310  596,049,920  390,753,280\n"
                "5.245 bits per weight\n"
            ),
            "",
        )

    @pytest.mark.parametrize("label", ["Q4_K_M", "Q5_K_M"])
    def test_an_older_file_from_the_index_next_to_the_config(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str], label: str
    ) -> None:
        config = _model_folder(tmp_path, "Llama-3.2-3B-Instruct", index=True)
        status, out, _ = _run(capsys, "predict", str(config), label, "--legacy", "--json")
        published = json.loads((_MODELS / "Llama-3.2-3B-Instruct.json").read_text())
        assert status == 0
        assert {name: tensor["type"] for name, tensor in json.loads(out)["tensors"].items()} == (
            published["types"][label]
        )

    def test_an_older_file_of_a_model_in_one_file(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        config = _model_folder(tmp_path, "SmolLM2-135M-Instruct", index=False)
        status, out, _ = _run(capsys, "predict", str(config), "Q4_K_M", "--legacy", "--json")
        expected = predict_legacy(
            Architecture.from_config(json.loads(config.read_text())), "Q4_K_M"
        )
        assert status == 0
        assert {
            name: Tensor(tensor["type"], tuple(tensor["shape"]))
            for name, tensor in json.loads(out)["tensors"].items()
        } == expected

    @pytest.mark.xfail(strict=True, reason="red: says nothing")
    def test_an_older_file_without_an_index_says_one_file_is_assumed(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        config = _model_folder(tmp_path, "SmolLM2-135M-Instruct", index=False)
        status, _, err = _run(capsys, "predict", str(config), "Q4_K_M", "--legacy")
        index = tmp_path / "model.safetensors.index.json"
        assert (status, err) == (
            0,
            f"nanse: no {index}, so the model is taken to be one safetensors file\n",
        )


class TestErrors:
    @pytest.mark.parametrize(
        ("content", "index"),
        [
            (b"\xff\xfe", False),
            (b"{model_type: llama}", False),
            (b"[1, 2]", False),
            (b'{"weight_map": {}}', True),
        ],
        ids=["not text", "not JSON", "not an object", "index not an object"],
    )
    def test_a_file_that_is_not_a_json_object(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        content: bytes,
        index: bool,  # noqa: FBT001
    ) -> None:
        config = _model_folder(tmp_path, "SmolLM2-135M-Instruct", index=False)
        broken = config.with_name("model.safetensors.index.json") if index else config
        broken.write_bytes(b"[]" if index else content)
        argv = ["predict", str(config), "Q4_K_M", *(["--legacy"] if index else [])]
        assert _run(capsys, *argv) == (1, "", f"nanse: {broken} is not a JSON object\n")

    @pytest.mark.parametrize(
        "content",
        [b"[" * 100_000 + b"]" * 100_000, b'{"vocab_size": ' + b"9" * 5000 + b"}"],
        ids=["nested too deep", "a number of 5000 digits"],
    )
    def test_json_python_cannot_read(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str], content: bytes
    ) -> None:
        config = tmp_path / "config.json"
        config.write_bytes(content)
        assert _run(capsys, "predict", str(config), "Q4_K_M") == (
            1,
            "",
            f"nanse: {config} is not a JSON object\n",
        )

    @pytest.mark.parametrize(
        ("weight_map", "message"),
        [
            (["a"], "the weight map must be a mapping, such as a dict, not list"),
            (
                {"model.layers.0.mlp.down_proj.weight": 1},
                "the weight map must map tensor names to file names, both str, not int 1",
            ),
        ],
        ids=["a list", "a file that is an int"],
    )
    def test_an_index_whose_weight_map_is_not_one(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        weight_map: object,
        message: str,
    ) -> None:
        config = _model_folder(tmp_path, "SmolLM2-135M-Instruct", index=False)
        index = config.with_name("model.safetensors.index.json")
        index.write_text(json.dumps({"weight_map": weight_map}))
        assert _run(capsys, "predict", str(config), "Q4_K_M", "--legacy") == (
            1,
            "",
            f"nanse: {index}: {message}\n",
        )

    def test_an_index_without_a_weight_map(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        config = _model_folder(tmp_path, "SmolLM2-135M-Instruct", index=False)
        index = config.with_name("model.safetensors.index.json")
        index.write_text('{"metadata": {}}')
        assert _run(capsys, "predict", str(config), "Q4_K_M", "--legacy") == (
            1,
            "",
            f"nanse: {index} has no weight_map\n",
        )

    def test_an_error_of_nanse(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        config = _model_folder(tmp_path, "SmolLM2-135M-Instruct", index=False)
        assert _run(capsys, "predict", str(config), "Q4_0") == (
            1,
            "",
            "nanse: Nanse predicts Q4_K_M and Q5_K_M, not 'Q4_0'\n",
        )

    def test_a_file_that_cannot_be_opened(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        missing = tmp_path / "missing.gguf"
        assert _run(capsys, "read", str(missing)) == (
            1,
            "",
            f"nanse: {missing}: No such file or directory\n",
        )

    @pytest.mark.parametrize("argv", [[], ["predict", "config.json"], ["write", "x"]])
    def test_wrong_arguments_exit_with_2(self, argv: list[str]) -> None:
        with pytest.raises(SystemExit) as stop:
            main(argv)
        assert stop.value.code == 2


@pytest.mark.parametrize(
    ("argv", "parts"),
    [
        (
            [],
            [
                "usage: nanse [-h] [--version] command ...",
                "Read a llama.cpp GGUF file, or predict one from a model's config.json.",
                "read      show the tensors of a GGUF file, from its header",
                "predict   predict the file llama.cpp's quantizer makes",
            ],
        ),
        (
            ["read"],
            [
                "usage: nanse read [-h] [--json] file",
                "file        a GGUF file",
                "--json      write JSON, for programs",
            ],
        ),
        (
            ["predict"],
            [
                "usage: nanse predict [-h] [--legacy] [--json] config quantization",
                "config        the model's config.json",
                "quantization  Q4_K_M or Q5_K_M",
                (
                    "--legacy      as llama.cpp before b3999 made it, with"
                    " model.safetensors.index.json next to config.json if any"
                ),
                "--json        write JSON, for programs",
            ],
        ),
    ],
    ids=["nanse", "read", "predict"],
)
def test_the_help(
    argv: list[str],
    parts: list[str],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Wide enough that argparse writes every line of help whole, and in no colour (3.14).
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    with pytest.raises(SystemExit) as stop:
        main([*argv, "--help"])
    assert stop.value.code == 0
    lines = [line.strip() for line in capsys.readouterr().out.splitlines()]
    for part in parts:
        assert part in lines


@pytest.mark.skipif(sys.platform == "win32", reason="needs a POSIX pipe")
def test_output_to_a_reader_that_has_gone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # As in `nanse read model.gguf | head -1`, once head has read its line and gone.
    read_end, write_end = os.pipe()
    os.close(read_end)
    with open(write_end, "w") as stdout:  # noqa: PTH123
        monkeypatch.setattr(sys, "stdout", stdout)
        status = main(["read", str(_gguf(tmp_path))])
        monkeypatch.undo()
    assert status == 1


def test_the_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stop:
        main(["--version"])
    assert stop.value.code == 0
    assert capsys.readouterr().out == "nanse 0.1.0.dev0\n"


def test_python_m_nanse_runs_the_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "argv", ["nanse", "read", str(_gguf(tmp_path))])
    with pytest.raises(SystemExit) as stop:
        runpy.run_module("nanse", run_name="__main__")
    assert stop.value.code == 0
    assert capsys.readouterr().out.endswith("4.713 bits per weight\n")


@pytest.mark.parametrize(
    ("size", "weights", "written"),
    [(1, 16000, "0.001"), (1, 16001, "0.000"), (1, 8, "1.000"), (7, 3, "18.667")],
)
def test_bits_per_weight_are_rounded_half_up(size: int, weights: int, written: str) -> None:
    assert _bits_per_weight(size, weights) == written
