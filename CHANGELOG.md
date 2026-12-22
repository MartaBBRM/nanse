# Changelog

Notable changes to Nanse. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.0] - 2026-12-23

First public release.

### Added

- `read_gguf`: the type and shape of every tensor in a GGUF file, read from its header
  alone and checked as llama.cpp checks them when it loads the file.
- `Tensor`: a tensor's type and shape, and the weights and bytes they give, for every
  tensor type of llama.cpp at commit `71cc0a444`.
- `Architecture`: the sizes of a model, read from its `config.json` with
  `Architecture.from_config`, and the shape of every tensor llama.cpp writes for it, for
  model types `llama`, `mistral`, `qwen2`, `qwen3` and `gemma2`. Configs whose tensors
  Nanse could only guess are refused, and so are models llama.cpp cannot load or run.
- `predict`: the type and shape of every tensor llama.cpp's quantizer writes for a model
  in `Q4_K_M` or `Q5_K_M`, and so the bytes its tensors take. `predict_legacy` predicts files
  made by llama.cpp before b3999, which gave more bits to layers in the order of the
  converted file.
- The `nanse` command, also `python -m nanse`: `nanse read` and `nanse predict` show a
  file's tensors by type, with their weights, bytes and bits per weight, or every tensor
  with `--json`.
- `NanseError`, the base of `InvalidTensorError`, `InvalidModelError`,
  `UnsupportedQuantizationError` and `InvalidFileError`, which are also `ValueError`.
  Values of the wrong type raise `TypeError`.

[Unreleased]: https://github.com/MartaBBRM/nanse/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/MartaBBRM/nanse/releases/tag/v0.1.0
