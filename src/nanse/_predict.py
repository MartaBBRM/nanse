"""The type of every tensor llama.cpp quantizes a model to, and so the file it makes."""

from __future__ import annotations

import re
from collections.abc import Mapping

from nanse._architecture import Architecture
from nanse._errors import InvalidModelError, UnsupportedQuantizationError
from nanse._ggml import BY_NAME
from nanse._messages import shown, type_name, written
from nanse._tensor import Tensor

# The rules below are llama.cpp's src/llama-quant.cpp at _ggml.LLAMA_CPP: the base type of
# each label, llama_tensor_get_type_impl for the tensors that get another, and
# tensor_type_fallback for rows that are not whole blocks.
_BASE = {"Q4_K_M": "Q4_K", "Q5_K_M": "Q5_K"}
# The output, and attn_v and ffn_down in the layers use_more_bits picks. llama.cpp gives
# the output Q8_0 when its rows are not whole blocks, as the fallback of Q6_K does.
_MORE_BITS = "Q6_K"
# The tensors that get more bits in some layers, by their names in the model's
# safetensors, and in the GGUF file.
_SOURCE = re.compile(r"model\.layers\.(0|[1-9][0-9]*)\.(self_attn\.v_proj|mlp\.down_proj)\.weight")
_KIND = {"self_attn.v_proj": "attn_v", "mlp.down_proj": "ffn_down"}
_FALLBACK = {"Q4_K": "Q5_0", "Q5_K": "Q5_1", "Q6_K": "Q8_0"}
# Vectors are not quantized, and the converter writes them in F32. (llama.cpp also keeps
# matrices named *_norm.weight, but these model types have none.)
_MATRIX = 2
_KEPT = "F32"
# A row of no whole blocks of any fallback either is kept in F16.
_UNUSUAL_SHAPE = "F16"
# llama.cpp takes some models of 80 layers for a 70B, and gives their attn_v Q5_K for Q4_K.
_LAYERS_OF_70B = 80
_ATTN_V_OF_70B = "Q5_K"


def predict(model: Architecture, quantization: str) -> dict[str, Tensor]:
    """Predict the type and shape of every tensor llama.cpp's quantizer writes for a model.

    The quantizer follows llama.cpp at 71cc0a444, given a GGUF file of the model in F16 or
    BF16 and no options. Tensors come in the order of Architecture.shapes. For files made
    before b3999 (2024-10-31), use predict_legacy.

    Raises:
        TypeError: The model is not an Architecture, or the label not a str.
        UnsupportedQuantizationError: The label is not Q4_K_M or Q5_K_M.

    Example:
        >>> from nanse import Architecture
        >>> config = {"architectures": ["LlamaForCausalLM"], "model_type": "llama",
        ...           "num_hidden_layers": 30, "hidden_size": 576,
        ...           "intermediate_size": 1536, "num_attention_heads": 9,
        ...           "num_key_value_heads": 3, "vocab_size": 49152,
        ...           "tie_word_embeddings": True}
        >>> tensors = predict(Architecture.from_config(config), "Q4_K_M")
        >>> tensors["blk.0.attn_q.weight"], tensors["token_embd.weight"].type
        (Tensor(type='Q5_0', shape=(576, 576)), 'Q8_0')
        >>> sum(tensor.size for tensor in tensors.values())
        103668480
    """
    base = _base(model, quantization)
    return _predict(model, base, _layers_by_number(model.layers))


def predict_legacy(
    model: Architecture, quantization: str, weight_map: Mapping[str, str] | None = None
) -> dict[str, Tensor]:
    """Predict a file made by llama.cpp before b3999 (2024-10-31), as many published ones are.

    Those versions gave more bits to the attn_v and ffn_down of the layers they met first
    and last, in the order of the converted file, not by number. The converter writes the
    safetensors files of a model in the order of their names, and the tensors of each in
    alphabetical order, so layer 10 comes before layer 2. `weight_map` is the "weight_map"
    of the model's model.safetensors.index.json, which says which file holds which tensor;
    a model in one file has none. Everything else is as in predict.

    Raises:
        TypeError: As in predict, or the weight map is not a mapping of str to str.
        UnsupportedQuantizationError: As in predict.
        InvalidModelError: The weight map lacks the v_proj or down_proj of a layer, or
            names a layer the model does not have.

    Example:
        >>> from nanse import Architecture
        >>> config = {"architectures": ["LlamaForCausalLM"], "model_type": "llama",
        ...           "num_hidden_layers": 16, "hidden_size": 2048,
        ...           "intermediate_size": 8192, "num_attention_heads": 32,
        ...           "num_key_value_heads": 8, "head_dim": 64, "vocab_size": 128256,
        ...           "tie_word_embeddings": True}
        >>> model = Architecture.from_config(config)
        >>> def more_bits(tensors):
        ...     return [layer for layer in range(16)
        ...             if tensors[f"blk.{layer}.ffn_down.weight"].type == "Q6_K"]
        >>> more_bits(predict(model, "Q4_K_M"))
        [0, 1, 4, 7, 10, 13, 14, 15]
        >>> more_bits(predict_legacy(model, "Q4_K_M"))
        [0, 1, 4, 7, 8, 9, 12, 15]
    """
    base = _base(model, quantization)
    if weight_map is not None:
        _check_names(weight_map)
    return _predict(model, base, _layers_in_file_order(weight_map, model.layers))


def _check_names(weight_map: object) -> None:
    """Check that a weight map maps tensor names to file names, all of them str."""
    if not isinstance(weight_map, Mapping):
        msg = f"the weight map must be a mapping, such as a dict, not {type_name(weight_map)}"
        raise TypeError(msg)
    for name, file in weight_map.items():
        for value in (name, file):
            if not isinstance(value, str):
                given = "None" if value is None else f"{type_name(value)} {written(value)}"
                msg = f"the weight map must map tensor names to file names, both str, not {given}"
                raise TypeError(msg)


def _base(model: Architecture, quantization: str) -> str:
    """Check the arguments, and give the type the label quantizes most tensors to."""
    if not isinstance(model, Architecture):
        msg = f"the model must be an Architecture, not {type_name(model)}"
        raise TypeError(msg)
    if not isinstance(quantization, str):
        msg = f"the quantization must be a str such as 'Q4_K_M', not {type_name(quantization)}"
        raise TypeError(msg)
    if quantization not in _BASE:
        msg = f"Nanse predicts Q4_K_M and Q5_K_M, not {shown(quantization)}"
        raise UnsupportedQuantizationError(msg)
    return _BASE[quantization]


def _predict(
    model: Architecture, base: str, order: Mapping[str, tuple[int, ...]]
) -> dict[str, Tensor]:
    """Predict every tensor, the layers of attn_v and ffn_down met in the given order."""
    output = "token_embd.weight" if model.tied else "output.weight"
    wanted = {output: _MORE_BITS}
    # The quantizer counts the attn_v and ffn_down tensors it meets, and use_more_bits
    # picks by that count.
    for kind, met in order.items():
        others = _ATTN_V_OF_70B if kind == "attn_v" and base == "Q4_K" and _is_70b(model) else base
        for count, layer in enumerate(met):
            more = _more_bits(count, model.layers)
            wanted[f"blk.{layer}.{kind}.weight"] = _MORE_BITS if more else others
    return {
        name: Tensor(
            _KEPT if len(shape) < _MATRIX else _fitting(wanted.get(name, base), shape[0]), shape
        )
        for name, shape in model.shapes.items()
    }


def _layers_by_number(layers: int) -> dict[str, tuple[int, ...]]:
    """Give the order llama.cpp meets layers in since b3999: by their number."""
    return {kind: tuple(range(layers)) for kind in _KIND.values()}


def _layers_in_file_order(
    weight_map: Mapping[str, str] | None, layers: int
) -> dict[str, tuple[int, ...]]:
    """Give the order of the converted file: safetensors files by name, then tensor names."""
    if weight_map is None:
        # One file, whose tensors come in alphabetical order.
        names = sorted(
            f"model.layers.{layer}.{source}.weight" for layer in range(layers) for source in _KIND
        )
    else:
        names = sorted(weight_map, key=lambda name: (weight_map[name], name))
    met: dict[str, list[int]] = {kind: [] for kind in _KIND.values()}
    for name in names:
        found = _SOURCE.fullmatch(name)
        if found is None:
            continue
        # A number longer than any layer count is refused before int(), which stops at
        # 4300 digits.
        if len(found[1]) > len(str(layers)) or int(found[1]) >= layers:
            msg = f"the weight map names {shown(name)}, but the model has {layers} layers"
            raise InvalidModelError(msg)
        layer = int(found[1])
        met[_KIND[found[2]]].append(layer)
    for source, kind in _KIND.items():
        if len(met[kind]) < layers:
            missing = min(set(range(layers)) - set(met[kind]))
            msg = f"the weight map has no model.layers.{missing}.{source}.weight"
            raise InvalidModelError(msg)
    return {kind: tuple(order) for kind, order in met.items()}


def _more_bits(layer: int, layers: int) -> bool:
    """Tell whether a layer gets more bits: the first and last eighth, and every third between."""
    # llama.cpp's use_more_bits, as written; % only ever meets a layer past the first eighth.
    return layer < layers // 8 or layer >= 7 * layers // 8 or (layer - layers // 8) % 3 == 2  # noqa: PLR2004


def _is_70b(model: Architecture) -> bool:
    """Tell whether llama.cpp takes the model for a 70B.

    src/models/llama.cpp and qwen2.cpp: 80 layers, and for llama (and mistral, which it
    converts as llama) fewer key-value heads than heads.
    """
    if model.layers != _LAYERS_OF_70B:
        return False
    if model.model_type == "qwen2":
        return True
    return model.model_type in {"llama", "mistral"} and model.kv_heads != model.heads


def _fitting(wanted: str, row: int) -> str:
    """Fall back to a type whose blocks fit the row, or to F16, as tensor_type_fallback does."""
    if not row % BY_NAME[wanted].block:
        return wanted
    fallback = _FALLBACK.get(wanted)
    if fallback is None or row % BY_NAME[fallback].block:
        return _UNUSUAL_SHAPE
    return fallback
