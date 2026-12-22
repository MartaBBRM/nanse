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
those llama.cpp's converter writes at commit `71cc0a444`. For 18 models of these types,
from SmolLM2-135M to Qwen2.5-32B, they match tensor by tensor a Q4_K_M file made with
llama.cpp, named for each model in `tests/data/models`. Files made with other tools can
differ: the GGUF of Qwen2.5-0.5B-Instruct that Qwen publishes has an `output.weight`,
though the model ties it to the token embedding.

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
