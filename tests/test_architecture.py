import json
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from nanse import Architecture, InvalidModelError

# Configs and tensor shapes of real models: config.json from the model's repository, and
# the shape of every tensor from the header of a Q4_K_M file of it on Hugging Face.
_MODELS = sorted((Path(__file__).parent / "data" / "models").glob("*.json"))

_SMOLLM2 = {
    "architectures": ["LlamaForCausalLM"],
    "model_type": "llama",
    "num_hidden_layers": 30,
    "hidden_size": 576,
    "intermediate_size": 1536,
    "num_attention_heads": 9,
    "num_key_value_heads": 3,
    "vocab_size": 49152,
    "tie_word_embeddings": True,
}


# The class llama.cpp's converter is chosen by, for each model type.
_CLASSES = {
    "gemma2": "Gemma2ForCausalLM",
    "llama": "LlamaForCausalLM",
    "mistral": "MistralForCausalLM",
    "qwen2": "Qwen2ForCausalLM",
    "qwen3": "Qwen3ForCausalLM",
}


def _config(**changes: Any) -> dict[str, Any]:
    """SmolLM2-135M's config, with some keys changed, or removed when given as ....

    A new model type comes with its own class in architectures, unless that is given too.
    """
    if changes.get("model_type") in _CLASSES and "architectures" not in changes:
        changes["architectures"] = [_CLASSES[changes["model_type"]]]
    config = {**_SMOLLM2, **changes}
    return {key: value for key, value in config.items() if value is not ...}


def _sizes(**changes: Any) -> dict[str, Any]:
    """The arguments of SmolLM2-135M's Architecture, with some changed."""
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
    return {**sizes, **changes}


@pytest.mark.parametrize("path", _MODELS, ids=[path.stem for path in _MODELS])
def test_every_tensor_of_a_real_file_comes_from_its_config(path: Path) -> None:
    model = json.loads(path.read_text())
    shapes = {name: tuple(shape) for name, shape in model["shapes"].items()}
    assert Architecture.from_config(model["config"]).shapes == shapes


def test_the_real_models_cover_every_model_type() -> None:
    models = [Architecture.from_config(json.loads(path.read_text())["config"]) for path in _MODELS]
    assert {model.model_type for model in models} == {
        "gemma2",
        "llama",
        "mistral",
        "qwen2",
        "qwen3",
    }


# The converter reads "type" for "rope_type" only at the top, with no per-layer-kind keys.
_RED_TYPE = pytest.mark.xfail(strict=True, raises=AssertionError, reason="red: type too deep")


class TestFromConfig:
    def test_sizes_are_read_from_their_keys(self) -> None:
        assert Architecture.from_config(_SMOLLM2) == Architecture(**_sizes())

    def test_without_key_value_heads_every_head_has_its_own(self) -> None:
        model = Architecture.from_config(_config(num_key_value_heads=...))
        assert model.kv_heads == 9

    @pytest.mark.parametrize("head", [..., None])
    def test_without_a_head_length_the_embedding_is_split_over_the_heads(
        self, head: object
    ) -> None:
        assert Architecture.from_config(_config(head_dim=head)).head == 64

    def test_one_is_a_size_like_any_other(self) -> None:
        model = Architecture.from_config(
            _config(num_hidden_layers=1, num_key_value_heads=1, head_dim=1)
        )
        assert (model.layers, model.kv_heads, model.head) == (1, 1, 1)

    def test_a_head_length_given_is_kept(self) -> None:
        assert Architecture.from_config(_config(head_dim=128)).head == 128

    @pytest.mark.parametrize("model_type", ["llama", "mistral", "qwen2", "qwen3"])
    def test_without_tie_word_embeddings_the_output_has_its_own_tensor(
        self, model_type: str
    ) -> None:
        model = Architecture.from_config(_config(model_type=model_type, tie_word_embeddings=...))
        assert not model.tied
        assert model.shapes["output.weight"] == (576, 49152)

    @pytest.mark.parametrize("tied", [False, ...])
    def test_gemma2_always_shares_the_token_embedding(self, tied: object) -> None:
        model = Architecture.from_config(_config(model_type="gemma2", tie_word_embeddings=tied))
        assert model.tied
        assert "output.weight" not in model.shapes

    @pytest.mark.parametrize(
        "changes",
        [
            {"rope_scaling": {"rope_type": "llama3", "factor": 8.0}},
            {"rope_scaling": {"type": "llama3"}},
            {"rope_scaling": {"rope_type": "LLaMA3"}},
            {"rope_parameters": {"rope_type": "llama3"}, "rope_scaling": None},
            {"rope_parameters": {"full_attention": {"rope_type": "llama3"}}},
            {"rope_scaling": {"rope_type": "llama3", "sliding_attention": {}}},
            {"model_type": "mistral", "rope_scaling": {"rope_type": "llama3"}},
        ],
    )
    def test_rope_scaled_the_llama_3_way_writes_rope_factors(self, changes: dict[str, Any]) -> None:
        model = Architecture.from_config(_config(**changes))
        assert model.rope_factors
        assert model.shapes["rope_freqs.weight"] == (32,)

    @pytest.mark.parametrize(
        "changes",
        [
            {},
            {"rope_scaling": None},
            {"rope_scaling": {"rope_type": "linear", "factor": 2.0}},
            {"rope_scaling": {"rope_type": None}},
            {"rope_scaling": "llama3"},
            {"rope_parameters": {"full_attention": "llama3"}},
            {"rope_parameters": {}, "rope_scaling": {"rope_type": "llama3"}},
            {"model_type": "qwen2", "rope_scaling": {"rope_type": "llama3"}},
            pytest.param(
                {"rope_parameters": {"full_attention": {"type": "llama3"}}},
                marks=_RED_TYPE,
                id="type under full_attention",
            ),
            pytest.param(
                {"rope_scaling": {"type": "llama3", "sliding_attention": {}}},
                marks=_RED_TYPE,
                id="type beside sliding_attention",
            ),
        ],
    )
    def test_other_rope_writes_no_rope_factors(self, changes: dict[str, Any]) -> None:
        model = Architecture.from_config(_config(**changes))
        assert not model.rope_factors
        assert "rope_freqs.weight" not in model.shapes

    def test_a_head_of_odd_length_has_one_rope_factor_more(self) -> None:
        model = Architecture.from_config(_config(head_dim=63, rope_scaling={"rope_type": "llama3"}))
        assert model.shapes["rope_freqs.weight"] == (32,)


@given(
    layers=st.integers(1, 6),
    model_type=st.sampled_from(["gemma2", "llama", "mistral", "qwen2", "qwen3"]),
)
def test_every_layer_has_the_tensors_of_the_first(layers: int, model_type: str) -> None:
    shapes = Architecture(**_sizes(layers=layers, model_type=model_type)).shapes
    first = {name[6:]: shape for name, shape in shapes.items() if name.startswith("blk.0.")}
    for layer in range(layers):
        prefix = f"blk.{layer}."
        assert {
            name[len(prefix) :]: shape for name, shape in shapes.items() if name.startswith(prefix)
        } == first
    assert len(shapes) == 2 + layers * len(first)


class TestRefusedConfig:
    @pytest.mark.parametrize(
        ("config", "message"),
        [
            (_config(model_type=...), "the config gives model_type as None, not a str"),
            (_config(model_type=7), "the config gives model_type as 7, not a str"),
            (
                _config(model_type="phi3"),
                "model type 'phi3' is not one Nanse knows: gemma2, llama, mistral, qwen2, qwen3",
            ),
            (_config(hidden_size=...), "the config has no hidden_size"),
            (_config(vocab_size=...), "the config has no vocab_size"),
            (
                _config(hidden_size="576"),
                "the config gives hidden_size as '576', not a positive whole number",
            ),
            (
                _config(num_hidden_layers=30.0),
                "the config gives num_hidden_layers as 30.0, not a positive whole number",
            ),
            (
                _config(intermediate_size=True),
                "the config gives intermediate_size as True, not a positive whole number",
            ),
            (
                _config(num_key_value_heads=0),
                "the config gives num_key_value_heads as 0, not a positive whole number",
            ),
            (
                _config(head_dim=-64),
                "the config gives head_dim as -64, not a positive whole number",
            ),
            (
                _config(num_attention_heads=10),
                "hidden_size 576 does not split evenly over 10 heads",
            ),
            (
                _config(tie_word_embeddings="yes"),
                "the config gives tie_word_embeddings as 'yes', not true or false",
            ),
        ],
    )
    def test_a_config_nanse_cannot_read(self, config: dict[str, Any], message: str) -> None:
        with pytest.raises(InvalidModelError) as error:
            Architecture.from_config(config)
        assert str(error.value) == message

    def test_a_huge_size_is_written_short(self) -> None:
        with pytest.raises(InvalidModelError) as error:
            Architecture.from_config(_config(vocab_size=-(10**5000)))
        assert str(error.value) == (
            "the config gives vocab_size as -10000000…00000000 (5001 digits),"
            " not a positive whole number"
        )

    @pytest.mark.parametrize(
        ("config", "name"), [(None, "None"), ([("model_type", "llama")], "list"), ("{}", "str")]
    )
    def test_a_config_that_is_not_a_mapping(self, config: object, name: str) -> None:
        with pytest.raises(TypeError) as error:
            Architecture.from_config(config)  # type: ignore[arg-type]
        assert str(error.value) == f"the config must be a mapping, such as a dict, not {name}"


_RED_CLASSES = pytest.mark.xfail(strict=True, raises=pytest.fail.Exception, reason="red")


@_RED_CLASSES
@pytest.mark.parametrize(
    ("architectures", "written"),
    [(..., "None"), ([], "[]"), ("LlamaForCausalLM", "'LlamaForCausalLM'")],
)
def test_a_config_without_a_list_of_classes(architectures: object, written: str) -> None:
    with pytest.raises(InvalidModelError) as error:
        Architecture.from_config(_config(architectures=architectures))
    assert str(error.value) == (
        f"the config gives architectures as {written}, not a list of class names"
    )


@_RED_CLASSES
@pytest.mark.parametrize(
    ("architectures", "written"),
    [
        (["LlamaModel"], "'LlamaModel'"),
        (["MistralForCausalLM"], "'MistralForCausalLM'"),
        ([7], "7"),
    ],
)
def test_a_class_llama_cpp_does_not_convert_as_the_model_type_says(
    architectures: object, written: str
) -> None:
    with pytest.raises(InvalidModelError) as error:
        Architecture.from_config(_config(architectures=architectures))
    assert str(error.value) == (
        f"the config's class {written} is not LlamaForCausalLM,"
        " which llama.cpp converts for model type 'llama'"
    )


class TestRefusedArchitecture:
    @pytest.mark.parametrize(
        ("changes", "message"),
        [
            ({"model_type": None}, "model_type must be a str, not None"),
            ({"model_type": b"llama"}, "model_type must be a str, not bytes"),
            ({"layers": 30.0}, "layers must be an int, not float"),
            ({"heads": True}, "heads must be an int, not bool"),
            ({"tied": 1}, "tied must be a bool, not int"),
            ({"rope_factors": None}, "rope_factors must be a bool, not None"),
        ],
    )
    def test_a_value_of_the_wrong_type(self, changes: dict[str, Any], message: str) -> None:
        with pytest.raises(TypeError) as error:
            Architecture(**_sizes(**changes))
        assert str(error.value) == message

    @pytest.mark.parametrize(
        ("changes", "message"),
        [
            (
                {"model_type": "gemma3"},
                "model type 'gemma3' is not one Nanse knows: gemma2, llama, mistral, qwen2, qwen3",
            ),
            ({"layers": 0}, "layers is 0, not a positive number"),
            ({"vocabulary": -1}, "vocabulary is -1, not a positive number"),
        ],
    )
    def test_a_value_that_cannot_be(self, changes: dict[str, Any], message: str) -> None:
        with pytest.raises(InvalidModelError) as error:
            Architecture(**_sizes(**changes))
        assert str(error.value) == message
