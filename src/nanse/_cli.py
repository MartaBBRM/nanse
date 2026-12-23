"""The nanse command: read a GGUF file, or predict one, and show where its bytes go."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from nanse import __version__
from nanse._architecture import Architecture
from nanse._errors import InvalidModelError, NanseError
from nanse._gguf import read_gguf
from nanse._predict import predict, predict_legacy

if TYPE_CHECKING:
    from collections.abc import Sequence

    from nanse._tensor import Tensor

# The file next to config.json that says which safetensors file holds which tensor.
_INDEX = "model.safetensors.index.json"


def main(argv: Sequence[str] | None = None) -> int:
    """Run the nanse command with `argv`, or the command line, and give its exit status.

    0 means done, 1 a file or model Nanse cannot read, and 2 wrong arguments, as argparse
    gives. Results go to standard output, errors to standard error.
    """
    arguments = _parser().parse_args(argv)
    try:
        tensors = arguments.run(arguments)
    except NanseError as error:
        sys.stderr.write(f"nanse: {error}\n")
        return 1
    except OSError as error:
        # As other commands say it: the path, then what the system said.
        sys.stderr.write(f"nanse: {error.filename}: {error.strerror}\n")
        return 1
    try:
        sys.stdout.write((_as_json(tensors) if arguments.json else _as_table(tensors)) + "\n")
        sys.stdout.flush()
    except BrokenPipeError:
        # The reader has gone, as head does once it has its lines. Python would try the
        # output again at exit, so from here it goes nowhere.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 1
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nanse",
        description="Read a llama.cpp GGUF file, or predict one from a model's config.json.",
    )
    parser.add_argument("--version", action="version", version=f"nanse {__version__}")
    commands = parser.add_subparsers(required=True, metavar="command")
    read = commands.add_parser("read", help="show the tensors of a GGUF file, from its header")
    read.add_argument("file", help="a GGUF file")
    read.set_defaults(run=_read)
    foretell = commands.add_parser("predict", help="predict the file llama.cpp's quantizer makes")
    foretell.add_argument("config", type=Path, help="the model's config.json")
    foretell.add_argument("quantization", help="Q4_K_M or Q5_K_M")
    foretell.add_argument(
        "--legacy",
        action="store_true",
        help=f"as llama.cpp before b3999 made it, with {_INDEX} next to config.json if any",
    )
    foretell.set_defaults(run=_predict)
    for command in (read, foretell):
        command.add_argument("--json", action="store_true", help="write JSON, for programs")
    return parser


def _read(arguments: argparse.Namespace) -> dict[str, Tensor]:
    return read_gguf(arguments.file)


def _predict(arguments: argparse.Namespace) -> dict[str, Tensor]:
    model = Architecture.from_config(_load(arguments.config))
    if not arguments.legacy:
        return predict(model, arguments.quantization)
    index = arguments.config.with_name(_INDEX)
    if not index.exists():
        # A model in several files would get the wrong types for some layers, so say so.
        sys.stderr.write(f"nanse: no {index}, so the model is taken to be one safetensors file\n")
        return predict_legacy(model, arguments.quantization)
    weight_map = _load(index).get("weight_map")
    if weight_map is None:
        msg = f"{index} has no weight_map"
        raise InvalidModelError(msg)
    try:
        return predict_legacy(model, arguments.quantization, weight_map)  # type: ignore[arg-type]
    except TypeError as error:
        # The model and the label are right by now, so only the weight map can be wrong.
        msg = f"{index}: {error}"
        raise InvalidModelError(msg) from error


def _load(path: Path) -> dict[str, object]:
    """Read a JSON object from a file, or refuse the file as not one."""
    try:
        loaded = json.loads(path.read_bytes())
    # ValueError covers text that is not UTF-8 or not JSON, and numbers of more digits than
    # Python converts; RecursionError, JSON nested deeper than Python goes.
    except (ValueError, RecursionError) as error:
        raise _not_an_object(path) from error
    if not isinstance(loaded, dict):
        raise _not_an_object(path)
    return loaded


def _not_an_object(path: Path) -> InvalidModelError:
    return InvalidModelError(f"{path} is not a JSON object")


def _by_type(tensors: dict[str, Tensor]) -> dict[str, tuple[int, int, int]]:
    """Count tensors, weights and bytes by type, the types holding the most bytes first."""
    counts: dict[str, tuple[int, int, int]] = {}
    for tensor in tensors.values():
        number, weights, size = counts.get(tensor.type, (0, 0, 0))
        counts[tensor.type] = (number + 1, weights + tensor.weights, size + tensor.size)
    return dict(sorted(counts.items(), key=lambda item: (-item[1][2], item[0])))


def _as_table(tensors: dict[str, Tensor]) -> str:
    rows: list[tuple[str, ...]] = [("type", "tensors", "weights", "bytes")]
    rows += [
        (kind, *(f"{count:,}" for count in counts)) for kind, counts in _by_type(tensors).items()
    ]
    weights = sum(tensor.weights for tensor in tensors.values())
    size = sum(tensor.size for tensor in tensors.values())
    rows.append(("total", f"{len(tensors):,}", f"{weights:,}", f"{size:,}"))
    widths = [max(len(row[column]) for row in rows) for column in range(4)]
    lines = [
        "  ".join([row[0].ljust(widths[0]), *(row[i].rjust(widths[i]) for i in range(1, 4))])
        for row in rows
    ]
    if weights:
        lines.append(f"{_bits_per_weight(size, weights)} bits per weight")
    return "\n".join(lines)


def _bits_per_weight(size: int, weights: int) -> str:
    """Write the bits a weight takes on average, to three places, rounded half up."""
    thousandths = (size * 8 * 2000 + weights) // (2 * weights)
    return f"{thousandths // 1000}.{thousandths % 1000:03d}"


def _as_json(tensors: dict[str, Tensor]) -> str:
    return json.dumps(
        {
            "size": sum(tensor.size for tensor in tensors.values()),
            "weights": sum(tensor.weights for tensor in tensors.values()),
            "by_type": {
                kind: {"tensors": number, "weights": weights, "bytes": size}
                for kind, (number, weights, size) in _by_type(tensors).items()
            },
            "tensors": {
                name: {"type": tensor.type, "shape": list(tensor.shape)}
                for name, tensor in tensors.items()
            },
        },
    )
