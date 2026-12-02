# acom2d-reproduce

This repository holds the minimal code to reproduce the figures of the
harmonic ACOM paper in molab notebooks.

The notebooks for Figs. 4-7 will follow.

The package `acom2d_repro` has three helpers:

- `fetch(path)` downloads one data file and checks its sha256.
- `pick()` selects a GPU if one exists, and the CPU if not.
- `compare(got, want)` and `table(rows)` compare your numbers with the paper.

## Install

1. Run `pip install .` in this folder.
2. Install `torch` if you want to use a GPU: `pip install ".[torch]"`.
3. Log in to Hugging Face if the dataset is private: `hf auth login`.

## Test

Run `pip install ".[test]"` and then `pytest -q`.

## License

Apache-2.0.
