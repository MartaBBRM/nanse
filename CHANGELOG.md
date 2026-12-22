# Changelog

Notable changes to Nanse. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `read_gguf`: the type and shape of every tensor in a GGUF file, read from its header
  alone and checked as llama.cpp checks them when it loads the file.
- `Tensor`: a tensor's type and shape, and the weights and bytes they give, for every
  tensor type of llama.cpp at commit `71cc0a444`.
- `Architecture`: the sizes of a model, read from its `config.json` with
  `Architecture.from_config`, and the shape of every tensor llama.cpp writes for it, for
  model types `llama`, `mistral`, `qwen2`, `qwen3` and `gemma2`. Models llama.cpp cannot
  load or run are refused: more than 512 layers, heads that do not split evenly over the
  key-value heads, or a tensor of more than 2**63 - 1 weights.
- `predict`: the type and shape of every tensor llama.cpp's quantizer writes for a model
  in `Q4_K_M` or `Q5_K_M`, and so the size of the file. `predict_legacy` predicts files
  made by llama.cpp before b3999, which gave more bits to layers in the order of the
  converted file.
- The `nanse` command, also `python -m nanse`: `nanse read` and `nanse predict` show a
  file's tensors by type, with their weights, bytes and bits per weight, or every tensor
  with `--json`.
- `NanseError`, the base of `InvalidTensorError`, `InvalidModelError`,
  `UnsupportedQuantizationError` and `InvalidFileError`, which are also `ValueError`.
  Values of the wrong type raise `TypeError`.

[Unreleased]: https://github.com/MartaBBRM/nanse/commits/main
