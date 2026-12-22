# Nanse

Predict the size and the tensor types of a llama.cpp GGUF file from a model's
`config.json`, before the file exists.

**Status:** early work, not released yet.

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
