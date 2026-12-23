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


# The only class Nanse reads for each model type.
_CLASSES = {
    "gemma2": "Gemma2ForCausalLM",
    "llama": "LlamaForCausalLM",
    "mistral": "MistralForCausalLM",
    "qwen2": "Qwen2ForCausalLM",
    "qwen3": "Qwen3ForCausalLM",
}


def _config(**changes: Any) -> dict[str, Any]:
    """SmolLM2-135M's config, with some keys changed, or removed when given as ....

    A new model type comes with its own class in architectures, unless that is given too,
    and qwen3 and gemma2 with the head_dim their configs always give.
    """
    if changes.get("model_type") in _CLASSES and "architectures" not in changes:
        changes["architectures"] = [_CLASSES[changes["model_type"]]]
    if changes.get("model_type") in {"qwen3", "gemma2"}:
        changes.setdefault("head_dim", 64)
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
            _config(num_hidden_layers=1, num_key_value_heads=1, head_dim=2)
        )
        assert (model.layers, model.kv_heads, model.head) == (1, 1, 2)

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
                id="type under full_attention",
            ),
            pytest.param(
                {"rope_scaling": {"type": "llama3", "sliding_attention": {}}},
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

    def test_a_huge_embedding_that_does_not_split_is_written_short(self) -> None:
        with pytest.raises(InvalidModelError) as error:
            Architecture.from_config(_config(hidden_size=10**5000 + 1, num_attention_heads=2))
        assert str(error.value) == (
            "hidden_size 10000000…00000001 (5001 digits) does not split evenly over 2 heads"
        )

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


@pytest.mark.parametrize(
    ("architectures", "written"),
    [
        (["LlamaModel"], "'LlamaModel'"),
        (["MistralForCausalLM"], "'MistralForCausalLM'"),
        ([7], "7"),
    ],
)
def test_a_class_nanse_does_not_read_for_the_model_type(
    architectures: object, written: str
) -> None:
    with pytest.raises(InvalidModelError) as error:
        Architecture.from_config(_config(architectures=architectures))
    assert str(error.value) == (
        f"the config's class {written} is not LlamaForCausalLM,"
        " the only class Nanse reads for model type 'llama'"
    )


class TestWhatNanseDoesNotGuess:
    @pytest.mark.parametrize(
        ("model_type", "key"),
        [
            ("llama", "attention_bias"),
            ("llama", "mlp_bias"),
            ("mistral", "attention_bias"),
            ("qwen2", "mlp_bias"),
            ("qwen3", "attention_bias"),
            ("gemma2", "attention_bias"),
        ],
    )
    def test_biases_nanse_does_not_predict(self, model_type: str, key: str) -> None:
        with pytest.raises(InvalidModelError) as error:
            Architecture.from_config(_config(model_type=model_type, **{key: True}))
        assert str(error.value) == (
            f"the config asks for biases ({key}), whose tensors Nanse does not predict"
            f" for model type {model_type!r}"
        )

    @pytest.mark.parametrize(
        ("model_type", "changes"),
        [
            ("llama", {"attention_bias": False, "mlp_bias": False}),
            ("qwen2", {"attention_bias": True}),
            ("qwen2", {"attention_bias": False}),
        ],
    )
    def test_biases_that_change_nothing(self, model_type: str, changes: dict[str, bool]) -> None:
        # Qwen2 has its biases whatever the config says, and they are predicted.
        model = Architecture.from_config(_config(model_type=model_type, **changes))
        assert model == Architecture.from_config(_config(model_type=model_type))

    def test_a_bias_flag_that_is_not_a_bool(self) -> None:
        with pytest.raises(InvalidModelError) as error:
            Architecture.from_config(_config(attention_bias="no"))
        assert str(error.value) == ("the config gives attention_bias as 'no', not true or false")

    @pytest.mark.parametrize("model_type", ["mistral", "qwen2", "qwen3", "gemma2"])
    def test_key_value_heads_not_given(self, model_type: str) -> None:
        # transformers gives each of these types its own default, not the heads.
        with pytest.raises(InvalidModelError) as error:
            Architecture.from_config(_config(model_type=model_type, num_key_value_heads=...))
        assert str(error.value) == (
            f"the config has no num_key_value_heads, which Nanse does not guess"
            f" for model type {model_type!r}"
        )

    @pytest.mark.parametrize("model_type", ["qwen3", "gemma2"])
    def test_a_head_length_not_given(self, model_type: str) -> None:
        with pytest.raises(InvalidModelError) as error:
            Architecture.from_config(_config(model_type=model_type, head_dim=...))
        assert str(error.value) == (
            f"the config has no head_dim, which Nanse does not guess for model type {model_type!r}"
        )

    @pytest.mark.parametrize("model_type", ["llama", "mistral", "qwen2"])
    def test_a_head_length_split_from_the_embedding(self, model_type: str) -> None:
        assert Architecture.from_config(_config(model_type=model_type)).head == 64

    @pytest.mark.parametrize(
        "name", ["Qwen/Qwen3-Reranker-0.6B", "/models/qwen3-reranker-4b", "Qwen3-VL-Reranker-2B"]
    )
    @pytest.mark.xfail(strict=True, raises=AssertionError, reason="red: says it is one")
    def test_a_qwen3_reranker(self, name: str) -> None:
        with pytest.raises(InvalidModelError) as error:
            Architecture.from_config(_config(model_type="qwen3", _name_or_path=name))
        assert str(error.value) == (
            "the config looks like a Qwen3 reranker's, which llama.cpp may convert with"
            " more tensors than Nanse predicts"
        )

    def test_a_qwen3_named_otherwise(self) -> None:
        config = _config(model_type="qwen3", _name_or_path="Qwen/Qwen3-0.6B")
        assert Architecture.from_config(config).model_type == "qwen3"

    @pytest.mark.parametrize(
        ("changes", "length"),
        [
            ({"vocabulary": 1}, "the vocabulary"),
            ({"feed_forward": 1}, "the feed-forward length"),
            ({"embedding": 1, "heads": 1, "kv_heads": 1}, "the embedding"),
            ({"heads": 1, "kv_heads": 1, "head": 1}, "the heads' length"),
            ({"heads": 2, "kv_heads": 1, "head": 1}, "the key-value heads' length"),
        ],
    )
    def test_a_matrix_of_one_row(self, changes: dict[str, int], length: str) -> None:
        with pytest.raises(InvalidModelError) as error:
            Architecture(**_sizes(**changes))
        assert str(error.value) == (
            f"{length} is 1, which makes a matrix of one row that llama.cpp does not quantize"
        )


def test_heads_as_many_as_the_length_of_a_head_make_no_matrix_of_one_row() -> None:
    model = Architecture(**_sizes(heads=8, kv_heads=8, head=8, embedding=64))
    assert model.shapes["blk.0.attn_k.weight"] == (64, 64)


class TestLimits:
    def test_512_layers_is_as_many_as_llama_cpp_loads(self) -> None:
        assert Architecture(**_sizes(layers=512)).layers == 512

    @pytest.mark.parametrize(("layers", "written"), [(513, "513"), (10**7, "10000000")])
    def test_more_layers_than_llama_cpp_loads(self, layers: int, written: str) -> None:
        with pytest.raises(InvalidModelError) as error:
            Architecture(**_sizes(layers=layers))
        assert str(error.value) == f"layers is {written}, more than the 512 llama.cpp loads"

    def test_a_config_of_too_many_layers_is_refused_before_any_tensor_is_made(self) -> None:
        with pytest.raises(InvalidModelError) as error:
            Architecture.from_config(_config(num_hidden_layers=10**7))
        assert str(error.value) == "layers is 10000000, more than the 512 llama.cpp loads"

    @pytest.mark.parametrize("kv_heads", [1, 3, 9])
    def test_key_value_heads_that_split_the_heads_evenly(self, kv_heads: int) -> None:
        assert Architecture(**_sizes(heads=9, kv_heads=kv_heads)).kv_heads == kv_heads

    @pytest.mark.parametrize("kv_heads", [2, 4, 18, 20])
    def test_key_value_heads_that_do_not(self, kv_heads: int) -> None:
        with pytest.raises(InvalidModelError) as error:
            Architecture(**_sizes(heads=9, kv_heads=kv_heads))
        assert str(error.value) == (
            f"9 heads do not split evenly over {kv_heads} key-value heads,"
            " as attention in llama.cpp needs"
        )

    def test_a_tensor_of_as_many_weights_as_llama_cpp_counts(self) -> None:
        # 2**63 - 1 = 64897 * 142123242012031 (64897 = 7 * 73 * 127).
        model = Architecture(**_sizes(embedding=64897, vocabulary=142123242012031))
        assert model.vocabulary * model.embedding == 2**63 - 1

    @pytest.mark.parametrize(
        ("changes", "weights"),
        [
            ({"embedding": 2**32, "vocabulary": 2**31}, "92233720…54775808 (19 digits)"),
            ({"embedding": 2**40, "feed_forward": 2**40}, "12089258…74706176 (25 digits)"),
            (
                {"embedding": 2**33, "heads": 2**30, "kv_heads": 2, "head": 1},
                "92233720…54775808 (19 digits)",
            ),
        ],
        ids=["token embedding", "feed-forward", "attention"],
    )
    def test_a_tensor_of_more_weights_than_llama_cpp_counts(
        self, changes: dict[str, int], weights: str
    ) -> None:
        with pytest.raises(InvalidModelError) as error:
            Architecture(**_sizes(**changes))
        assert str(error.value) == (
            f"the largest tensor would hold {weights} weights, more than the 2**63 - 1"
            " llama.cpp counts"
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
