# Nanse

Predict the size and the tensor types of a llama.cpp GGUF file from a model's
`config.json`, before the file exists.

**Status:** early work, not released yet.

## The tensors of a model, from its config

`Architecture.from_config` reads a model's `config.json` and gives the name and shape of
every tensor llama.cpp will write for it, before any file is made:

```python
>>> import json
>>> from nanse import Architecture
>>> config = json.loads("""{"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
...     "num_hidden_layers": 28,
...     "hidden_size": 1024, "intermediate_size": 3072, "num_attention_heads": 16,
...     "num_key_value_heads": 8, "head_dim": 128, "vocab_size": 151936,
...     "tie_word_embeddings": true}""")
>>> shapes = Architecture.from_config(config).shapes
>>> len(shapes), shapes["blk.0.attn_q.weight"], shapes["blk.0.attn_q_norm.weight"]
(310, (1024, 2048), (128,))

```

Model types `llama`, `mistral`, `qwen2`, `qwen3` and `gemma2` are read. The shapes are
those llama.cpp's converter writes at commit `71cc0a444`. For 20 models of these types,
from SmolLM2-135M to Qwen2.5-72B, they match tensor by tensor a Q4_K_M file made with
llama.cpp, named for each model in `tests/data/models`. Files made with other tools can
differ: the GGUF of Qwen2.5-0.5B-Instruct that Qwen publishes has an `output.weight`,
though the model ties it to the token embedding.

## Predict a quantized file

`predict` gives the type and shape of every tensor llama.cpp's quantizer writes for a
model, and so the size of the file, before it is made:

```python
>>> from nanse import predict, predict_legacy
>>> tensors = predict(Architecture.from_config(config), "Q4_K_M")
>>> tensors["blk.0.attn_v.weight"], tensors["blk.4.attn_v.weight"].type
(Tensor(type='Q6_K', shape=(1024, 1024)), 'Q4_K')
>>> sum(tensor.size for tensor in tensors.values())
390753280

```

Labels `Q4_K_M` and `Q5_K_M` are predicted, as llama.cpp at commit `71cc0a444` makes
them from a model in F16 or BF16 with no options. What the predictions are checked
against, in `tests/data`:

- six files made with that commit (Llama-3.2-1B, Qwen2.5-0.5B and SmolLM2-135M, in
  both labels): every tensor;
- files published on Hugging Face for 20 models, up to Llama-3.1-70B and Qwen2.5-72B:
  the size of each, to the byte, in both labels, and every tensor in 19 of them, with
  `predict` or `predict_legacy` (below). The other, gemma-2-2b-it, was converted from a
  copy of the model kept in two safetensors files, whose order the tests do not have.

### Files made before llama.cpp b3999

Until b3999 (October 2024), llama.cpp gave more bits to the attn_v and ffn_down of the
layers it met first and last in the converted file, not by their number; many published
files are that old. `predict_legacy` predicts them. The converter writes the safetensors
files of a model in the order of their names and the tensors of each alphabetically, so
it needs the `weight_map` of the model's `model.safetensors.index.json`, if it has one:

```python
>>> def more_bits(tensors):
...     return [layer for layer in range(28)
...             if tensors[f"blk.{layer}.ffn_down.weight"].type == "Q6_K"]
>>> more_bits(predict(Architecture.from_config(config), "Q4_K_M"))
[0, 1, 2, 5, 8, 11, 14, 17, 20, 23, 24, 25, 26, 27]
>>> more_bits(predict_legacy(Architecture.from_config(config), "Q4_K_M"))
[0, 1, 5, 6, 7, 8, 9, 10, 13, 16, 19, 21, 24, 27]

```

The size is the same either way; only which layers get more bits changes.

## On the command line

The `nanse` command shows where the bytes of a file go, by tensor type, for a file or a
prediction:

```sh
$ nanse predict Qwen3-0.6B/config.json Q4_K_M
type   tensors      weights        bytes
Q4_K       168  381,681,664  214,695,936
Q6_K        29  214,302,720  175,795,200
F32        113       65,536      262,144
total      310  596,049,920  390,753,280
5.245 bits per weight
```

`nanse read model.gguf` does the same for a file, from its header. `--legacy` predicts as
llama.cpp before b3999, with the model's `model.safetensors.index.json` if it is next to
`config.json`, and `--json` writes every tensor as JSON, for other programs. Errors go to
standard error, with exit status 1, or 2 for wrong arguments.

## Read a GGUF file

`read_gguf` reads the type and shape of every tensor from the header of a GGUF file,
without reading the weights. It checks the header and the layout of the data as llama.cpp
does when it loads the file, with two small differences named in its docstring; what the
metadata and the weights say is not checked:

```python
from nanse import read_gguf

# A Q4_K_M file of SmolLM2-135M-Instruct, made with llama.cpp at 71cc0a444.
tensors = read_gguf("SmolLM2-135M-Instruct-Q4_K_M.gguf")
tensors["blk.0.ffn_down.weight"]  # Tensor(type='Q6_K', shape=(1536, 576))
sum(tensor.size for tensor in tensors.values())  # 103668480 bytes
```

A `Tensor` knows the bytes it takes from its type and shape, block by block, as llama.cpp
stores it:

```python
>>> from nanse import Tensor
>>> Tensor("Q4_K", (4096, 4096)).size
9437184
>>> Tensor("Q6_K", (4096, 4096)).size
13762560

```

Tensor types and their sizes are those of llama.cpp at commit `71cc0a444`.

## License

MIT, © Marta Błahuta.
