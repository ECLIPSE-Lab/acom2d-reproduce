# acom2d-reproduce

This repository reproduces Figs. 4-7 of the article

> S. You, J. Metz, J. Boehmer, M. Wu, J. Will, J. Vollhüter, S. Neumeier,
> P.-C. Liao, J. Bachmann, E. Spiecker, P. M. Pelz.
> *Automated crystal orientation mapping by analytic azimuthal-harmonic
> correlation of sparse Bragg peak lists.* arXiv:2612.06060 (2026).
> [doi:10.48550/arXiv.2612.06060](https://doi.org/10.48550/arXiv.2612.06060)

Each figure has one marimo notebook. molab, the hosted notebook service of
marimo, opens each notebook from GitHub. The notebooks run the public
scatterem 0.6.0 code on the deposited data and compare every number with the
article.

## Open in molab

| figure | notebook | GPU run time |
|---|---|---|
| Fig. 4: Sb2Se3, a bent film (section 3.4) | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/ECLIPSE-Lab/acom2d-reproduce/blob/v1.0/notebooks/fig4_sb2se3.py) `fig4_sb2se3.py` | about 40 min |
| Fig. 5: Au film in the SEM (section 3.5) | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/ECLIPSE-Lab/acom2d-reproduce/blob/v1.0/notebooks/fig5_au_sem.py) `fig5_au_sem.py` | about 5 min |
| Fig. 6: harmonic averaging and the split-half test (section 3.5) | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/ECLIPSE-Lab/acom2d-reproduce/blob/v1.0/notebooks/fig6_au_sem_split.py) `fig6_au_sem_split.py` | about 2 min |
| Fig. 7: NiAl-Cr(Mo) composite, MAPED (section 3.6) | [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/ECLIPSE-Lab/acom2d-reproduce/blob/v1.0/notebooks/fig7_nialcrmo.py) `fig7_nialcrmo.py` | about 3 min |

The links open the notebooks of tag `v1.0`. To run a notebook:

1. Click its molab badge.
2. Switch on the GPU in the notebook specs.
3. Run all cells.

Each notebook installs its dependencies from its header (PEP 723):
`scatterem==0.6.0` from PyPI and this repository at tag `v1.0`. It downloads
only the data files that it needs and checks each file by its sha256. You
need no account and no token. The run times were measured on an NVIDIA RTX
PRO 5000 Blackwell (48 GB).

Without a GPU, each notebook runs a small block of the scan and compares
only what that block can give. The CPU fallback is not tested on molab.
Fig. 4 on the CPU needs about 14 GB RAM (measured locally on 4 cores).

The Au raw scan is 8.15 GB. The raw switch of Figs. 5 and 6 reads only the
frames of a block of scan rows, with HTTP range requests. The NiAl-Cr(Mo) raw
scans are not public. Fig. 7 starts from the deposited peak lists;
`start_from = "raw"` stops with an error before any download.

## Software and data

| item | identifier |
|---|---|
| scatterem 0.6.0 | [doi:10.5281/zenodo.24772844](https://doi.org/10.5281/zenodo.24772844), [github.com/scatterem/scatterem](https://github.com/scatterem/scatterem), PyPI `scatterem==0.6.0` |
| this repository, version 1.0.0 (tag `v1.0`) | [doi:10.5281/zenodo.24772846](https://doi.org/10.5281/zenodo.24772846) |
| Sb2Se3 data (Fig. 4) | [doi:10.5281/zenodo.24723074](https://doi.org/10.5281/zenodo.24723074) |
| Au SEM data (Figs. 5 and 6) | [doi:10.5281/zenodo.24289984](https://doi.org/10.5281/zenodo.24289984) |
| NiAl-Cr(Mo) data (Fig. 7) | [doi:10.5281/zenodo.24723076](https://doi.org/10.5281/zenodo.24723076) |
| WS2 and AuAgPd peak lists and maps (not used by the notebooks) | [doi:10.5281/zenodo.24289986](https://doi.org/10.5281/zenodo.24289986) |
| Hugging Face copy of the data | [huggingface.co/datasets/philipp-pelz/acom2d-paper](https://huggingface.co/datasets/philipp-pelz/acom2d-paper), tag `v1.0` |

The notebooks download the data from the Hugging Face copy. Its files are
byte-identical to the Zenodo records. `MANIFEST.json` of each dataset folder
lists the sha256 of each file, and `acom2d_repro.data.fetch` checks it.

## The package

The package `acom2d_repro` has three helpers and one module per figure:

- `fetch(path)` downloads one data file and checks its sha256.
- `pick()` selects a GPU if one exists, and the CPU if not.
- `compare(got, want)` and `table(rows)` compare your numbers with the
  article.
- `acom2d_repro.sb2se3` holds the Fig. 4 pipeline. `expected/sb2se3.json`
  holds the scatterem 0.6.0 values, the article values and the tolerances.
- `acom2d_repro.au_sem` holds the Figs. 5 and 6 pipeline and a range reader
  of the `raw_csr` files. `expected/au_sem.json` holds its values.
- `acom2d_repro.nialcrmo` holds the Fig. 7 pipeline (ring calibration,
  matching, misorientation). `expected/nialcrmo.json` holds its values.

The step scripts of the article are not public; they are available from the
authors on request. The docstring of each module names the step script that
each function follows. The py4DSTEM and pyxem runs of Fig. 4 are in
`comparison/` (see its README).

## Run locally

1. Install the package, scatterem and marimo:
   `pip install ".[notebooks]"`.
2. Install a `torch` build that matches your GPU driver, if the default
   wheel does not.
3. Run `marimo edit notebooks/fig4_sb2se3.py`, or
   `marimo export html notebooks/fig4_sb2se3.py -o fig4.html`.

## Test

1. Install the test dependencies: `pip install ".[test]"`.
2. Run `pytest -q`.

The tests download data files from the Hugging Face copy.

## Cite

Cite the article and the version DOI of this repository.
`CITATION.cff` holds the metadata.

## License

Apache-2.0.
