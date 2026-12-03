# acom2d-reproduce

This repository holds the minimal code to reproduce the figures of the
harmonic ACOM paper in molab notebooks.

## Notebooks

- `notebooks/fig4_sb2se3.py`: Fig. 4 (Sb2Se3, section 3.4). It runs about
  35 min on a GPU. Without a GPU, it runs a small block of the crop.
- `notebooks/fig5_au_sem.py`: Fig. 5 (Au film in the SEM, section 3.5). It
  runs about 5 min on a GPU. Without a GPU, it runs a band of scan rows.
- `notebooks/fig6_au_sem_split.py`: Fig. 6 (harmonic averaging and the
  split-half test, section 3.5). It runs about 2 min on a GPU. Without a GPU,
  it runs a band of scan rows.
- `notebooks/fig7_nialcrmo.py`: Fig. 7 (NiAl-Cr(Mo) composite, MAPED,
  section 3.6). It runs about 3 min on a GPU. Without a GPU, it runs a band
  of 12 scan rows.

The CPU fallback is not tested on molab. Fig. 4 on the CPU needs about
14 GB RAM (measured locally on 4 cores).

The Au raw scan is 8.15 GB. The raw switch of Figs. 5 and 6 reads only the
frames of a block of scan rows, with HTTP range requests.

The NiAl-Cr(Mo) raw scans are not public. Fig. 7 starts from the deposited
peak lists; `start_from = "raw"` stops with an error before any download.

To run a notebook locally:

1. Install the package and marimo: `pip install . marimo`.
2. Run `marimo edit notebooks/fig4_sb2se3.py`, or
   `marimo export html notebooks/fig4_sb2se3.py -o fig4.html`.

The package `acom2d_repro` has three helpers and one module per figure:

- `fetch(path)` downloads one data file and checks its sha256.
- `pick()` selects a GPU if one exists, and the CPU if not.
- `compare(got, want)` and `table(rows)` compare your numbers with the paper.
- `acom2d_repro.sb2se3` holds the Fig. 4 pipeline. `expected/sb2se3.json`
  holds the scatterem 0.6.0 values, the paper values and the tolerances.
- `acom2d_repro.au_sem` holds the Figs. 5 and 6 pipeline and a range reader
  of the `raw_csr` files. `expected/au_sem.json` holds its values.
- `acom2d_repro.nialcrmo` holds the Fig. 7 pipeline (ring calibration,
  matching, misorientation). `expected/nialcrmo.json` holds its values.

## Install

1. Run `pip install .` in this folder.
2. Install `torch` if you want to use a GPU: `pip install ".[torch]"`.
3. Log in to Hugging Face if the dataset is private: `hf auth login`.

## Test

Run `pip install ".[test]"` and then `pytest -q`.

## License

Apache-2.0.
