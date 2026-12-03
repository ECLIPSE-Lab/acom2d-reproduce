# py4DSTEM and pyxem runs of Fig. 4

Fig. 4 of the paper compares scatterem with py4DSTEM and pyxem on the two
Sb2Se3 scans (`ef` and `noef`). The scripts in this folder made the py4DSTEM
and pyxem orientation maps of that comparison.

The notebooks do not run these scripts. `notebooks/fig4_sb2se3.py` loads
their deposited outputs (`<scan>_orientations_py4dstem_matched_cuda.npz` and
`<scan>_orientations_pyxem.npz`) and scores them with the same yardstick as
scatterem. Figs. 5-7 do not use py4DSTEM or pyxem.

## Files

| file | what it does | environment |
|---|---|---|
| `sb2se3/step0_cache.py` | decompresses one raw ARINA scan into `cube_u16.npy` (pyxem needs the dense patterns) | h5py, hdf5plugin |
| `sb2se3/step4_py4dstem.py` | py4DSTEM ACOM on the calibrated peak lists (`--mode wu`, `native` or `matched`) | `envs/py4dstem.txt` |
| `sb2se3/step4b_merge.py` | joins the shares of a split step-4 run | NumPy |
| `sb2se3/step5_pyxem.py` | pyxem template matching on the dense patterns | `envs/pyxem.yml` |
| `sb2se3/common.py` | constants and helpers of all steps | NumPy |
| `sb2se3/structure.py` | the 20 atoms of the Sb2Se3 cell that every code uses | NumPy |

The paper used the `matched` mode of step 4 (scatterem's kernel width,
excitation error and intensity power on a 1° grid) with `--cuda`, and
step 5 with its default settings. The two codes run on every second scan
position in both directions (25,600 positions per scan).

`envs/py4dstem.txt` is a pip requirements file (py4DSTEM 0.14.18, CuPy for
CUDA 12). `envs/pyxem.yml` is a conda environment file (pyxem 0.21.0,
diffsims 0.7.0, orix 0.15.0). Make it with
`conda env create -f envs/pyxem.yml`.

## Inputs

The inputs are in the Sb2Se3 data record
([doi:10.5281/zenodo.24723074](https://doi.org/10.5281/zenodo.24723074),
also in the Hugging Face dataset `philipp-pelz/acom2d-paper`, folder
`sb2se3/`).

1. Set `SB2SE3_DATA` to a folder with the raw files of the record
   (`Sb2Se3_320@15nm_20kHz_Y0p7_*_master.h5` and `*_data_000001.h5`).
2. Set `SB2SE3_WORK` to an empty work folder.
3. For each scan `<s>` (`ef`, `noef`), copy these files of the record into
   `$SB2SE3_WORK/<s>/` and remove the `<s>_` prefix of the name:
   `<s>_peaks_px.npz` (peak lists, step 1), `<s>_calibration.json`
   (calibration, step 2) and `<s>_scatterem_log.json` (the plan parameters
   that the `matched` mode reads).
4. For pyxem, run `python sb2se3/step0_cache.py --label <s>` first. The cube
   of one scan needs 7.5 GB of disk space.

Then run, from the folder `sb2se3/`:

```bash
python step4_py4dstem.py --label ef --mode matched --cuda
python step5_pyxem.py --label ef
```

## Notes

- The deposited py4DSTEM and pyxem outputs come from runs on the peak lists
  and the calibration of an earlier development version of scatterem. The
  peak lists and the calibration of the record come from scatterem 0.6.0.
  The README of the data record lists which files come from which run. A new
  run on the 0.6.0 inputs can differ from the deposited maps by a small
  number of matches.
- py4DSTEM matches a few patterns per second. The paper split step 4 into
  shares (`--part i --nparts N`) on several GPUs and joined them with
  `step4b_merge.py`.
- pyxem processes about 6 patterns per second on a CPU (one scan: about
  1.2 h for the match).
