"""The tensors llama.cpp writes for a model, from the model's config.json."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from nanse._errors import InvalidModelError
from nanse._messages import number, shown, type_name, written
from nanse._tensor import MOST_WEIGHTS

# The llama.cpp files the rules below come from, at _ggml.LLAMA_CPP: conversion/llama.py,
# qwen.py and gemma.py, and gguf-py/gguf/constants.py for the names.

# Tensors of every layer, by name, with their shapes in terms of the sizes they depend on.
_LAYER = (
    ("attn_norm.weight", ("embedding",)),
    ("attn_q.weight", ("embedding", "query")),
    ("attn_k.weight", ("embedding", "key_value")),
    ("attn_v.weight", ("embedding", "key_value")),
    ("attn_output.weight", ("query", "embedding")),
    ("ffn_norm.weight", ("embedding",)),
    ("ffn_gate.weight", ("embedding", "feed_forward")),
    ("ffn_up.weight", ("embedding", "feed_forward")),
    ("ffn_down.weight", ("feed_forward", "embedding")),
)
_MORE_IN_A_LAYER = {
    "llama": (),
    "mistral": (),
    "qwen2": (
        ("attn_q.bias", ("query",)),
        ("attn_k.bias", ("key_value",)),
        ("attn_v.bias", ("key_value",)),
    ),
    "qwen3": (
        ("attn_q_norm.weight", ("head",)),
        ("attn_k_norm.weight", ("head",)),
    ),
    "gemma2": (
        ("post_attention_norm.weight", ("embedding",)),
        ("post_ffw_norm.weight", ("embedding",)),
    ),
}
# The only class Nanse reads for each model type, as the first of the config's architectures.
# llama.cpp converts more classes with the same converters, such as LlamaModel, but their
# tensors are not checked, so Nanse refuses them rather than guess.
_CLASSES = {
    "gemma2": "Gemma2ForCausalLM",
    "llama": "LlamaForCausalLM",
    "mistral": "MistralForCausalLM",
    "qwen2": "Qwen2ForCausalLM",
    "qwen3": "Qwen3ForCausalLM",
}
# Model types for which transformers gives num_key_value_heads, or head_dim, a default of
# its own when the config leaves it out, not the number of heads, or the embedding split
# over the heads.
_OWN_KEY_VALUE_HEADS = {"mistral", "qwen2", "qwen3", "gemma2"}
_OWN_HEAD_LENGTH = {"qwen3", "gemma2"}
# Flags that ask the converter for biases. Not every type heeds both (mistral heeds
# neither; qwen2, qwen3 and gemma2 no mlp_bias), but Nanse refuses either one, to be
# safe. qwen2 has its attention biases whatever the config says.
_BIASES = ("attention_bias", "mlp_bias")
_ALWAYS_BIASED = {"qwen2": "attention_bias"}
# Words in _name_or_path that suggest a Qwen3 reranker. The converter does not read that
# key: it knows a reranker by the name of its folder or its README (conversion/qwen.py).
_RERANKERS = ("qwen3-reranker", "qwen3-vl-reranker")
# Gemma 2 ties the output to the token embedding whatever the config says; for the other
# types, transformers leaves them untied unless tie_word_embeddings says otherwise.
_ALWAYS_TIED = {"gemma2"}
# Of these types, only the Llama converter (llama, mistral) writes rope_freqs, and only for
# RoPE scaled the Llama 3 way.
_LLAMA_CONVERTER = {"llama", "mistral"}

# llama.cpp loads at most this many layers (LLAMA_MAX_LAYERS, src/llama-hparams.h).
_MOST_LAYERS = 512

_SIZES = ("layers", "embedding", "feed_forward", "heads", "kv_heads", "head", "vocabulary")


@dataclass(frozen=True, slots=True)
class Architecture:
    """The sizes of a model that decide which tensors its GGUF file holds, and their shapes.

    Sizes are positive ints: layers, the embedding and feed-forward lengths, the attention
    heads and key-value heads, the length of a head and the vocabulary. `tied` says the
    output shares the token embedding, and `rope_factors` that rope_freqs is written.

    Raises:
        TypeError: A size is not an int, or a flag not a bool.
        InvalidModelError: The model type is not one Nanse knows, a size is not positive,
            there are more than 512 layers, the heads do not split evenly over the
            key-value heads, a tensor would hold more than 2**63 - 1 weights, or a
            length of 1 makes a matrix of one row.

    Example:
        >>> config = {"architectures": ["LlamaForCausalLM"], "model_type": "llama",
        ...           "num_hidden_layers": 30, "hidden_size": 576,
        ...           "intermediate_size": 1536, "num_attention_heads": 9,
        ...           "num_key_value_heads": 3, "vocab_size": 49152,
        ...           "tie_word_embeddings": True}
        >>> model = Architecture.from_config(config)
        >>> model.shapes["blk.0.attn_k.weight"], len(model.shapes)
        ((576, 192), 272)
    """

    model_type: str
    layers: int
    embedding: int
    feed_forward: int
    heads: int
    kv_heads: int
    head: int
    vocabulary: int
    tied: bool
    rope_factors: bool

    def __post_init__(self) -> None:
        """Check the model type, sizes and flags, the limits of llama.cpp, and one-row matrices."""
        self._check_values()
        self._check_limits()
        self._check_rows()

    def _check_values(self) -> None:
        """Check the model type, that sizes are positive ints, and that flags are bools."""
        if not isinstance(self.model_type, str):
            msg = f"model_type must be a str, not {type_name(self.model_type)}"
            raise TypeError(msg)
        if self.model_type not in _CLASSES:
            known = ", ".join(sorted(_CLASSES))
            msg = f"model type {shown(self.model_type)} is not one Nanse knows: {known}"
            raise InvalidModelError(msg)
        for field in _SIZES:
            size = getattr(self, field)
            if type(size) is not int:
                msg = f"{field} must be an int, not {type_name(size)}"
                raise TypeError(msg)
            if size < 1:
                msg = f"{field} is {number(size)}, not a positive number"
                raise InvalidModelError(msg)
        for field in ("tied", "rope_factors"):
            if type(getattr(self, field)) is not bool:
                msg = f"{field} must be a bool, not {type_name(getattr(self, field))}"
                raise TypeError(msg)

    def _check_limits(self) -> None:
        """Refuse what llama.cpp cannot load or run, before any tensor is made."""
        if self.layers > _MOST_LAYERS:
            msg = f"layers is {number(self.layers)}, more than the {_MOST_LAYERS} llama.cpp loads"
            raise InvalidModelError(msg)
        # Attention multiplies each key-value head with as many heads (ggml_can_mul_mat).
        if self.heads % self.kv_heads:
            msg = (
                f"{number(self.heads)} heads do not split evenly over"
                f" {number(self.kv_heads)} key-value heads, as attention in llama.cpp needs"
            )
            raise InvalidModelError(msg)
        # Every matrix has rows or columns of the embedding's length, so the largest holds
        # that many times the longest of the other lengths.
        largest = self.embedding * max(self.vocabulary, self.feed_forward, self.heads * self.head)
        if largest > MOST_WEIGHTS:
            msg = (
                f"the largest tensor would hold {number(largest)} weights,"
                " more than the 2**63 - 1 llama.cpp counts"
            )
            raise InvalidModelError(msg)

    def _check_rows(self) -> None:
        """Refuse a matrix of one row, which llama.cpp runs but whose type Nanse cannot tell."""
        # ggml_n_dims takes such a matrix for a vector, which llama-quantize leaves in the
        # type it was converted to, F16 or BF16, and a config does not say which.
        for length, size in (
            ("the embedding", self.embedding),
            ("the vocabulary", self.vocabulary),
            ("the feed-forward length", self.feed_forward),
            ("the heads' length", self.heads * self.head),
            ("the key-value heads' length", self.kv_heads * self.head),
        ):
            if size == 1:
                msg = (
                    f"{length} is 1, which makes a matrix of one row"
                    " that llama.cpp does not quantize"
                )
                raise InvalidModelError(msg)

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> Architecture:
        """Read the architecture from a model's config.json, as llama.cpp's converter does.

        Raises:
            TypeError: The config is not a mapping.
            InvalidModelError: The config lacks a size, gives one that is not a positive
                whole number, is of a model type Nanse does not know, or names a class
                other than the one Nanse reads for its model type; or Nanse could only
                guess its tensors: it asks for biases, leaves out num_key_value_heads or
                head_dim where transformers has a default of its own, or looks like a
                Qwen3 reranker's. Its sizes are then checked as by Architecture.
        """
        if not isinstance(config, Mapping):
            msg = f"the config must be a mapping, such as a dict, not {type_name(config)}"
            raise TypeError(msg)
        model_type = config.get("model_type")
        if not isinstance(model_type, str):
            msg = f"the config gives model_type as {written(model_type)}, not a str"
            raise InvalidModelError(msg)
        _check_class(config, model_type)
        _check_not_guessed(config, model_type)
        embedding = _size(config, "hidden_size")
        heads = _size(config, "num_attention_heads")
        # The converter splits the embedding over the heads when head_dim is missing or null.
        if config.get("head_dim") is None:
            if embedding % heads:
                msg = (
                    f"hidden_size {number(embedding)} does not split evenly over"
                    f" {number(heads)} heads"
                )
                raise InvalidModelError(msg)
            head = embedding // heads
        else:
            head = _size(config, "head_dim")
        return cls(
            model_type,
            layers=_size(config, "num_hidden_layers"),
            embedding=embedding,
            feed_forward=_size(config, "intermediate_size"),
            heads=heads,
            kv_heads=_size(config, "num_key_value_heads", default=heads),
            head=head,
            vocabulary=_size(config, "vocab_size"),
            tied=_tied(config, model_type),
            rope_factors=model_type in _LLAMA_CONVERTER and _rope_type(config) == "llama3",
        )

    @property
    def shapes(self) -> dict[str, tuple[int, ...]]:
        """Give the shape of every tensor, row length first, as in the GGUF file.

        Example:
            >>> config = {"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
            ...           "num_hidden_layers": 28, "hidden_size": 1024,
            ...           "intermediate_size": 3072, "num_attention_heads": 16,
            ...           "num_key_value_heads": 8, "head_dim": 128, "vocab_size": 151936,
            ...           "tie_word_embeddings": True}
            >>> Architecture.from_config(config).shapes["blk.0.attn_q.weight"]
            (1024, 2048)
        """
        length = {
            "embedding": self.embedding,
            "feed_forward": self.feed_forward,
            "query": self.heads * self.head,
            "key_value": self.kv_heads * self.head,
            "head": self.head,
        }
        shapes: dict[str, tuple[int, ...]] = {
            "token_embd.weight": (self.embedding, self.vocabulary)
        }
        if not self.tied:
            shapes["output.weight"] = (self.embedding, self.vocabulary)
        shapes["output_norm.weight"] = (self.embedding,)
        if self.rope_factors:
            # One factor for every two dimensions of a head.
            shapes["rope_freqs.weight"] = (-(-self.head // 2),)
        layer = _LAYER + _MORE_IN_A_LAYER[self.model_type]
        for block in range(self.layers):
            for name, sizes in layer:
                shapes[f"blk.{block}.{name}"] = tuple(length[size] for size in sizes)
        return shapes


def _size(config: Mapping[str, object], key: str, default: int | None = None) -> int:
    """Read a size from the config: a positive whole number."""
    size = config.get(key, default)
    if size is None:
        msg = f"the config has no {key}"
        raise InvalidModelError(msg)
    if type(size) is not int or size < 1:
        msg = f"the config gives {key} as {written(size)}, not a positive whole number"
        raise InvalidModelError(msg)
    return size


def _check_class(config: Mapping[str, object], model_type: str) -> None:
    """Refuse a config whose class is not the one Nanse reads for its model type."""
    classes = config.get("architectures")
    if not isinstance(classes, list) or not classes:
        msg = f"the config gives architectures as {written(classes)}, not a list of class names"
        raise InvalidModelError(msg)
    expected = _CLASSES.get(model_type)
    if expected is not None and classes[0] != expected:
        msg = (
            f"the config's class {written(classes[0])} is not {expected},"
            f" the only class Nanse reads for model type {shown(model_type)}"
        )
        raise InvalidModelError(msg)


def _check_not_guessed(config: Mapping[str, object], model_type: str) -> None:
    """Refuse a config whose tensors Nanse could only guess at."""
    for key in _BIASES:
        biased = config.get(key, False)
        if type(biased) is not bool:
            msg = f"the config gives {key} as {written(biased)}, not true or false"
            raise InvalidModelError(msg)
        if biased and _ALWAYS_BIASED.get(model_type) != key:
            msg = (
                f"the config asks for biases ({key}), whose tensors Nanse does not predict"
                f" for model type {shown(model_type)}"
            )
            raise InvalidModelError(msg)
    for key, types in (
        ("num_key_value_heads", _OWN_KEY_VALUE_HEADS),
        ("head_dim", _OWN_HEAD_LENGTH),
    ):
        if model_type in types and config.get(key) is None:
            msg = (
                f"the config has no {key}, which Nanse does not guess"
                f" for model type {shown(model_type)}"
            )
            raise InvalidModelError(msg)
    name = config.get("_name_or_path")
    if (
        model_type == "qwen3"
        and isinstance(name, str)
        and any(reranker in name.lower() for reranker in _RERANKERS)
    ):
        msg = (
            "the config looks like a Qwen3 reranker's, which llama.cpp may convert with"
            " more tensors than Nanse predicts"
        )
        raise InvalidModelError(msg)


def _tied(config: Mapping[str, object], model_type: str) -> bool:
    """Tell whether the output shares the token embedding, so no output.weight is written."""
    if model_type in _ALWAYS_TIED:
        return True
    tied = config.get("tie_word_embeddings", False)
    if type(tied) is not bool:
        msg = f"the config gives tie_word_embeddings as {written(tied)}, not true or false"
        raise InvalidModelError(msg)
    return tied


def _rope_type(config: Mapping[str, object]) -> object:
    """Give the RoPE type the converter reads, from rope_parameters or rope_scaling.

    Settings split by kind of layer are read under full_attention, and "type" stands for
    "rope_type" only in settings that are not split, as the converter has it.
    """
    rope = config.get("rope_parameters", config.get("rope_scaling")) or {}
    if not isinstance(rope, Mapping):
        return None
    if "full_attention" in rope or "sliding_attention" in rope:
        rope = rope.get("full_attention", rope)
        kind = rope.get("rope_type") if isinstance(rope, Mapping) else None
    else:
        kind = rope.get("rope_type", rope.get("type"))
    return kind.lower() if isinstance(kind, str) else None
