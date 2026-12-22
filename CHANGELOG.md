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
- `NanseError`, the base of `InvalidTensorError` and `InvalidFileError`, which are also
  `ValueError`. Values of the wrong type raise `TypeError`.
