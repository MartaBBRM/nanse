"""The type of every tensor llama.cpp quantizes a model to, and so the file it makes."""

from __future__ import annotations

from typing import TYPE_CHECKING

from nanse._architecture import Architecture
from nanse._errors import UnsupportedQuantizationError
from nanse._ggml import BY_NAME
from nanse._messages import shown, type_name
from nanse._tensor import Tensor

if TYPE_CHECKING:
    from collections.abc import Mapping

# The rules below are llama.cpp's src/llama-quant.cpp at _ggml.LLAMA_CPP: the base type of
# each label, llama_tensor_get_type_impl for the tensors that get another, and
# tensor_type_fallback for rows that are not whole blocks.
_BASE = {"Q4_K_M": "Q4_K", "Q5_K_M": "Q5_K"}
# The output, and attn_v and ffn_down in the layers use_more_bits picks. llama.cpp gives
# the output Q8_0 when its rows are not whole blocks, as the fallback of Q6_K does.
_MORE_BITS = "Q6_K"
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
    BF16 and no options. Tensors come in the order of Architecture.shapes.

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
    if not isinstance(model, Architecture):
        msg = f"the model must be an Architecture, not {type_name(model)}"
        raise TypeError(msg)
    if not isinstance(quantization, str):
        msg = f"the quantization must be a str such as 'Q4_K_M', not {type_name(quantization)}"
        raise TypeError(msg)
    if quantization not in _BASE:
        msg = f"Nanse predicts Q4_K_M and Q5_K_M, not {shown(quantization)}"
        raise UnsupportedQuantizationError(msg)
    base = _BASE[quantization]
    output = "token_embd.weight" if model.tied else "output.weight"
    return {
        name: Tensor(_type(model, base, output, name, shape), shape)
        for name, shape in model.shapes.items()
    }


def _type(model: Architecture, base: str, output: str, name: str, shape: tuple[int, ...]) -> str:
    """Give the type llama.cpp's quantizer picks for one tensor."""
    if len(shape) < _MATRIX:
        return _KEPT
    wanted = _MORE_BITS if name == output else _layer_type(model, base, name)
    return _fitting(wanted, shape[0])


def _layer_type(model: Architecture, base: str, name: str) -> str:
    """Give attn_v and ffn_down more bits in the layers use_more_bits picks."""
    kind = name.split(".")[-2]
    if kind not in {"attn_v", "ffn_down"}:
        return base
    layer = int(name.split(".")[1])
    if _more_bits(layer, model.layers):
        return _MORE_BITS
    if kind == "attn_v" and base == "Q4_K" and _is_70b(model):
        return _ATTN_V_OF_70B
    return base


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


def predict_legacy(
    model: Architecture, quantization: str, weight_map: Mapping[str, str] | None = None
) -> dict[str, Tensor]:
    """Predict a file made by llama.cpp before b3999 (2024-10-31), as many published ones are."""
    raise NotImplementedError
