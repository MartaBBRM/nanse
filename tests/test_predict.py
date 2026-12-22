import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from nanse import (
    Architecture,
    InvalidModelError,
    Tensor,
    UnsupportedQuantizationError,
    predict,
    predict_legacy,
)

_DATA = Path(__file__).parent / "data"
# Real models: config.json, and for each label the shape and type of every tensor in a file
# published on Hugging Face (see test_architecture.py).
_MODELS = sorted((_DATA / "models").glob("*.json"))
# Files quantized for these tests with llama.cpp at 71cc0a444, the commit Nanse follows,
# from GGUF files of the models in F16: the type and shape of every tensor.
_MADE_HERE = sorted((_DATA / "made_here").glob("*.json"))
# Published files made after llama.cpp began to pick the layers that get more bits by
# their number (ab3d71f97, 2024-11-01). The other files are older: the same number of
# attn_v and ffn_down tensors get more bits in them, but not always the same ones.
_PICKED_BY_NUMBER = {"Qwen3-0.6B", "Qwen3-4B", "Qwen3-8B"}
# Published files made before b3999 (2024-10-31), when llama.cpp met layers in the order of
# the converted file: all but the Qwen3 files and gemma-2-2b-it. The gemma-2-2b-it file
# was converted from Google's repository, which keeps the model in two safetensors files;
# the config and weight map here come from a copy in one file, so their order differs.
_PICKED_IN_FILE_ORDER = sorted(
    {path.stem for path in _MODELS} - _PICKED_BY_NUMBER - {"gemma-2-2b-it"}
)
_LABELS = ("Q4_K_M", "Q5_K_M")


def _model(name: str) -> dict[str, Any]:
    model: dict[str, Any] = json.loads((_DATA / "models" / f"{name}.json").read_text())
    return model


def _published(model: dict[str, Any], label: str) -> dict[str, Tensor]:
    return {
        name: Tensor(model["types"][label][name], tuple(shape))
        for name, shape in model["shapes"].items()
    }


def _architecture(**changes: Any) -> Architecture:
    """SmolLM2-135M's architecture, with some sizes changed."""
    sizes = {
        "model_type": "llama",
        "layers": 30,
        "embedding": 576,
        "feed_forward": 1536,
        "heads": 9,
        "kv_heads": 3,
        "head": 64,
        "vocabulary": 49152,
        "tied": True,
        "rope_factors": False,
    }
    return Architecture(**{**sizes, **changes})


@pytest.mark.parametrize("path", _MADE_HERE, ids=[path.stem for path in _MADE_HERE])
def test_every_tensor_of_a_file_made_by_the_same_llama_cpp(path: Path) -> None:
    made = json.loads(path.read_text())
    # A source file can differ from what the config gives; the data says how, and why.
    model = replace(
        Architecture.from_config(_model(made["model"])["config"]), **made.get("changes", {})
    )
    expected = {
        name: Tensor(tensor["type"], tuple(tensor["shape"]))
        for name, tensor in made["tensors"].items()
    }
    assert predict(model, made["quantization"]) == expected


@pytest.mark.parametrize("label", _LABELS)
@pytest.mark.parametrize("path", _MODELS, ids=[path.stem for path in _MODELS])
def test_the_size_of_a_published_file(path: Path, label: str) -> None:
    model = json.loads(path.read_text())
    predicted = predict(Architecture.from_config(model["config"]), label)
    published = _published(model, label)
    assert sum(tensor.size for tensor in predicted.values()) == sum(
        tensor.size for tensor in published.values()
    )


@pytest.mark.parametrize("label", _LABELS)
@pytest.mark.parametrize("name", sorted(_PICKED_BY_NUMBER))
def test_every_tensor_of_a_published_file_made_since_layers_are_picked_by_number(
    name: str, label: str
) -> None:
    model = _model(name)
    assert predict(Architecture.from_config(model["config"]), label) == _published(model, label)


@pytest.mark.parametrize("label", _LABELS)
@pytest.mark.parametrize("name", _PICKED_IN_FILE_ORDER)
def test_every_tensor_of_a_published_file_made_before_layers_were_picked_by_number(
    name: str, label: str
) -> None:
    model = _model(name)
    predicted = predict_legacy(
        Architecture.from_config(model["config"]), label, model["weight_map"]
    )
    assert predicted == _published(model, label)


def _more_bits(tensors: dict[str, Tensor], kind: str, layers: int) -> set[int]:
    return {
        layer for layer in range(layers) if tensors[f"blk.{layer}.{kind}.weight"].type == "Q6_K"
    }


def _weight_map(
    layers: int, file_of: dict[tuple[int, str], str], default: str = "model.safetensors"
) -> dict[str, str]:
    """A weight map with every layer's v_proj and down_proj, in `default` unless said."""
    return {
        f"model.layers.{layer}.{source}.weight": file_of.get((layer, source), default)
        for layer in range(layers)
        for source in ("self_attn.v_proj", "mlp.down_proj")
    }


class TestLegacy:
    def test_layers_of_one_file_are_met_in_alphabetical_order(self) -> None:
        # Met as 0, 1, 10, 11, ..., 15, 2, ..., 9; use_more_bits picks the counts 0, 1, 4,
        # 7, 10, 13, 14 and 15 of 16.
        model = _architecture(layers=16, embedding=512, heads=8, kv_heads=4)
        for weight_map in (None, _weight_map(16, {})):
            tensors = predict_legacy(model, "Q4_K_M", weight_map)
            assert _more_bits(tensors, "ffn_down", 16) == {0, 1, 4, 7, 8, 9, 12, 15}
            assert _more_bits(tensors, "attn_v", 16) == {0, 1, 4, 7, 8, 9, 12, 15}

    def test_files_are_met_in_the_order_of_their_names(self) -> None:
        # Layers 8 to 15 in the first file, met as 10, ..., 15, 8, 9, then 0 to 7.
        file_of = {
            (layer, source): "model-00001-of-00002.safetensors"
            for layer in range(8, 16)
            for source in ("self_attn.v_proj", "mlp.down_proj")
        }
        weight_map = _weight_map(16, file_of, "model-00002-of-00002.safetensors")
        model = _architecture(layers=16, embedding=512, heads=8, kv_heads=4)
        tensors = predict_legacy(model, "Q5_K_M", weight_map)
        assert _more_bits(tensors, "ffn_down", 16) == {2, 5, 6, 7, 9, 10, 11, 14}

    def test_attn_v_and_ffn_down_are_counted_apart(self) -> None:
        # The v_proj of layer 0 alone is in the second file, so it is the last attn_v met.
        weight_map = _weight_map(
            8,
            {(0, "self_attn.v_proj"): "model-00002-of-00002.safetensors"},
            "model-00001-of-00002.safetensors",
        )
        model = _architecture(layers=8, embedding=512, heads=8, kv_heads=4)
        tensors = predict_legacy(model, "Q4_K_M", weight_map)
        assert _more_bits(tensors, "ffn_down", 8) == {0, 3, 6, 7}
        assert _more_bits(tensors, "attn_v", 8) == {0, 1, 4, 7}

    def test_other_tensors_of_the_weight_map_change_nothing(self) -> None:
        model = _architecture(layers=16, embedding=512, heads=8, kv_heads=4)
        weight_map = {
            **_weight_map(16, {}),
            "model.embed_tokens.weight": "a.safetensors",
            "model.layers.0.self_attn.q_proj.weight": "z.safetensors",
            "model.layers.01.mlp.down_proj.weight": "a.safetensors",
        }
        assert predict_legacy(model, "Q4_K_M", weight_map) == predict_legacy(model, "Q4_K_M")

    def test_only_the_layers_of_attn_v_and_ffn_down_change(self) -> None:
        # Layers 8, 9 and 12 get more bits by file order, 10, 13 and 14 by number.
        model = _architecture(layers=16, embedding=512, heads=8, kv_heads=4)
        old, new = predict_legacy(model, "Q4_K_M"), predict(model, "Q4_K_M")
        assert {name for name in new if old[name] != new[name]} == {
            f"blk.{layer}.{kind}.weight"
            for layer in (8, 9, 10, 12, 13, 14)
            for kind in ("attn_v", "ffn_down")
        }

    @pytest.mark.parametrize(
        ("weight_map", "message"),
        [
            (
                {
                    name: file
                    for name, file in _weight_map(16, {}).items()
                    if name != "model.layers.3.self_attn.v_proj.weight"
                },
                "the weight map has no model.layers.3.self_attn.v_proj.weight",
            ),
            (
                {
                    name: file
                    for name, file in _weight_map(16, {}).items()
                    if "down_proj" not in name
                },
                "the weight map has no model.layers.0.mlp.down_proj.weight",
            ),
            (
                {**_weight_map(16, {}), "model.layers.16.mlp.down_proj.weight": "x"},
                (
                    "the weight map names model.layers.16.mlp.down_proj.weight,"
                    " but the model has 16 layers"
                ),
            ),
        ],
        ids=["no v_proj of a layer", "no down_proj at all", "a layer too many"],
    )
    def test_a_weight_map_of_another_model(self, weight_map: dict[str, str], message: str) -> None:
        model = _architecture(layers=16, embedding=512, heads=8, kv_heads=4)
        with pytest.raises(InvalidModelError) as error:
            predict_legacy(model, "Q4_K_M", weight_map)
        assert str(error.value) == message

    @pytest.mark.parametrize(
        ("extra", "written"),
        [
            ({7: "model.safetensors"}, "int 7"),
            ({"model.norm.weight": None}, "None"),
            ({"model.norm.weight": 1}, "int 1"),
            ({"model.norm.weight": ["a.safetensors"]}, "list ['a.safetensors']"),
        ],
        ids=["a key that is an int", "a file that is None", "a file that is an int", "a list"],
    )
    def test_a_weight_map_of_names_that_are_not_str(
        self, extra: dict[Any, Any], written: str
    ) -> None:
        weight_map: dict[Any, Any] = {**_weight_map(16, {}), **extra}
        model = _architecture(layers=16, embedding=512, heads=8, kv_heads=4)
        with pytest.raises(TypeError) as error:
            predict_legacy(model, "Q4_K_M", weight_map)
        assert str(error.value) == (
            f"the weight map must map tensor names to file names, both str, not {written}"
        )

    @pytest.mark.xfail(strict=True, raises=ValueError, reason="red: int() of 5000 digits")
    def test_a_layer_number_of_5000_digits(self) -> None:
        model = _architecture(layers=16, embedding=512, heads=8, kv_heads=4)
        name = "model.layers." + "9" * 5000 + ".mlp.down_proj.weight"
        with pytest.raises(InvalidModelError) as error:
            predict_legacy(model, "Q4_K_M", {**_weight_map(16, {}), name: "a.safetensors"})
        assert str(error.value) == (
            "the weight map names 'model.l….weight' (5036 characters), but the model has 16 layers"
        )

    def test_a_weight_map_that_is_not_a_mapping(self) -> None:
        with pytest.raises(TypeError) as error:
            predict_legacy(_architecture(), "Q4_K_M", ["model.safetensors"])  # type: ignore[arg-type]
        assert str(error.value) == "the weight map must be a mapping, such as a dict, not list"

    def test_the_label_and_model_are_checked_as_in_predict(self) -> None:
        with pytest.raises(UnsupportedQuantizationError):
            predict_legacy(_architecture(), "Q4_0")
        with pytest.raises(TypeError):
            predict_legacy({}, "Q4_K_M")  # type: ignore[arg-type]


@pytest.mark.parametrize("name", ["Meta-Llama-3.1-70B-Instruct", "Qwen2.5-72B-Instruct"])
def test_a_70b_model_gets_q5_k_for_attn_v_where_q4_k_m_gives_q4_k(name: str) -> None:
    model = _model(name)
    predicted = predict(Architecture.from_config(model["config"]), "Q4_K_M")
    published = _published(model, "Q4_K_M")
    kinds = [
        tensor.type
        for tensor_name, tensor in predicted.items()
        if tensor_name.endswith("attn_v.weight")
    ]
    assert sorted(kinds) == sorted(
        tensor.type
        for tensor_name, tensor in published.items()
        if tensor_name.endswith("attn_v.weight")
    )
    assert set(kinds) == {"Q5_K", "Q6_K"}


class TestRules:
    def test_the_layers_that_get_more_bits(self) -> None:
        tensors = predict(_architecture(layers=16, embedding=512, heads=8, kv_heads=4), "Q4_K_M")
        more = [
            layer for layer in range(16) if tensors[f"blk.{layer}.ffn_down.weight"].type == "Q6_K"
        ]
        # use_more_bits: the first and last eighth, and every third layer between.
        assert more == [0, 1, 4, 7, 10, 13, 14, 15]
        assert [
            layer for layer in range(16) if tensors[f"blk.{layer}.attn_v.weight"].type == "Q6_K"
        ] == more

    @pytest.mark.parametrize(
        ("label", "base", "fallback"), [("Q4_K_M", "Q4_K", "Q5_0"), ("Q5_K_M", "Q5_K", "Q5_1")]
    )
    def test_rows_that_are_not_whole_blocks_fall_back(
        self, label: str, base: str, fallback: str
    ) -> None:
        tensors = predict(_architecture(embedding=576, feed_forward=1536), label)
        # Rows of 576 weights are not whole blocks of 256; rows of 1536 are. Layer 3 of 30
        # gets no more bits, layer 0 does.
        assert tensors["blk.3.attn_q.weight"].type == fallback
        assert tensors["blk.3.ffn_down.weight"].type == base
        assert tensors["blk.0.attn_v.weight"].type == "Q8_0"

    def test_rows_that_are_not_whole_blocks_of_32_are_kept_in_f16(self) -> None:
        tensors = predict(_architecture(embedding=200, heads=4, kv_heads=2, head=50), "Q4_K_M")
        assert tensors["blk.2.attn_q.weight"].type == "F16"
        assert tensors["blk.0.attn_v.weight"].type == "F16"
        assert tensors["token_embd.weight"].type == "F16"

    @pytest.mark.parametrize(("embedding", "kind"), [(2048, "Q6_K"), (576, "Q8_0")])
    @pytest.mark.parametrize("label", _LABELS)
    def test_the_output_gets_q6_k_or_q8_0_and_the_embedding_follows_when_tied(
        self, embedding: int, kind: str, label: str
    ) -> None:
        tied = predict(_architecture(embedding=embedding, heads=8, kv_heads=4, head=64), label)
        assert tied["token_embd.weight"].type == kind
        untied = predict(
            _architecture(embedding=embedding, heads=8, kv_heads=4, head=64, tied=False), label
        )
        assert untied["output.weight"].type == kind
        assert untied["token_embd.weight"].type != kind

    def test_vectors_and_norms_stay_in_f32(self) -> None:
        tensors = predict(_architecture(model_type="qwen2", rope_factors=False), "Q4_K_M")
        kept = {name for name, tensor in tensors.items() if tensor.type == "F32"}
        assert kept == {name for name in tensors if name.endswith(("_norm.weight", ".bias"))}

    @pytest.mark.parametrize(
        ("changes", "kind"),
        [
            ({"layers": 80, "kv_heads": 3}, "Q5_K"),
            ({"layers": 80, "kv_heads": 9}, "Q4_K"),
            ({"layers": 79, "kv_heads": 3}, "Q4_K"),
            ({"layers": 80, "model_type": "mistral", "kv_heads": 3}, "Q5_K"),
            ({"layers": 80, "model_type": "qwen2", "kv_heads": 9}, "Q5_K"),
            ({"layers": 80, "model_type": "qwen3", "kv_heads": 3}, "Q4_K"),
            ({"layers": 80, "model_type": "gemma2", "kv_heads": 3}, "Q4_K"),
        ],
    )
    def test_attn_v_of_a_model_llama_cpp_takes_for_a_70b(
        self, changes: dict[str, Any], kind: str
    ) -> None:
        model = _architecture(embedding=2048, heads=9, head=256, **changes)
        # Layer 13 gets no more bits in 80 layers, nor in 79.
        assert predict(model, "Q4_K_M")["blk.13.attn_v.weight"].type == kind
        assert predict(model, "Q5_K_M")["blk.13.attn_v.weight"].type == "Q5_K"


@given(layers=st.integers(1, 100), label=st.sampled_from(_LABELS))
def test_more_bits_go_to_the_same_layers_in_attn_v_and_ffn_down(layers: int, label: str) -> None:
    tensors = predict(_architecture(layers=layers, embedding=512, heads=8, kv_heads=8), label)
    attn_v = [tensors[f"blk.{layer}.attn_v.weight"].type == "Q6_K" for layer in range(layers)]
    ffn_down = [tensors[f"blk.{layer}.ffn_down.weight"].type == "Q6_K" for layer in range(layers)]
    assert attn_v == ffn_down
    # The last eighth is never empty, so the last layer always gets more bits.
    assert attn_v[-1]


class TestRefused:
    @pytest.mark.parametrize("label", ["Q4_0", "q4_k_m", "Q4_K_S", ""])
    def test_a_label_nanse_does_not_predict(self, label: str) -> None:
        with pytest.raises(UnsupportedQuantizationError) as error:
            predict(_architecture(), label)
        assert str(error.value) == f"Nanse predicts Q4_K_M and Q5_K_M, not {label!r}"

    def test_a_label_that_is_not_a_str(self) -> None:
        with pytest.raises(TypeError) as error:
            predict(_architecture(), 15)  # type: ignore[arg-type]
        assert str(error.value) == "the quantization must be a str such as 'Q4_K_M', not int"

    def test_a_model_that_is_not_an_architecture(self) -> None:
        with pytest.raises(TypeError) as error:
            predict({"model_type": "llama"}, "Q4_K_M")  # type: ignore[arg-type]
        assert str(error.value) == "the model must be an Architecture, not dict"
