# molab test run, December 2026

This record gives the result of the private test of the four notebooks on
molab (marimo's hosted notebooks), run on 2026-12-02. Every check row of every
GPU-session run is ok. Step 3 (a CPU-only molab session) was dropped by the
owner; the notebooks are tested on GPU only.
The molab runs needed no fix. After them, fix round 1 cut the host memory of
the Fig. 4 CPU path (see "Fig. 4 CPU path: memory fix"); the molab runs used
the code before that fix (commit d3aae9d). A local GPU run of Fig. 4 with the
fixed code is ok too (see "Fig. 4 GPU re-run with the fixed code").

## Session and software

| item | value |
|---|---|
| service | molab GPU session, driven from a workstation with the marimo-pair skill |
| GPU | NVIDIA RTX PRO 6000 Blackwell Server Edition, 95 GiB, sm_120, driver CUDA 13.2 |
| host | 20 cores, 160 GiB RAM, gVisor kernel |
| Python | 3.13.11 |
| scatterem | 0.6.0 (wheel from the private Hugging Face dataset, `wheels/`) |
| acom2d_repro | 0.1.0 (wheel from `wheels/`; its files are identical to commit d3aae9d) |
| torch | 2.11.0+cu130 (preinstalled by molab, not changed) |
| warp-lang | 1.20.0 (CUDA toolkit 13.4) |
| numpy | 2.4.6 (preinstalled) |
| marimo | 0.25.2 (preinstalled) |
| data | Hugging Face `philipp-pelz/acom2d-paper`, tag `v1.0`, sha256 checks of `acom2d_repro.data.fetch` |
| notebooks | commit d3aae9d |

### Install

The notebooks' PEP 723 dependencies (`scatterem==0.6.0` and the git URL of
`acom2d-repro` at tag `v1.0`) resolve only on preprint day. For this test,
the two wheels came from the `wheels/` folder of the private dataset:

1. Download both wheels with `huggingface_hub.hf_hub_download(..., repo_type="dataset")`.
2. Install both with `uv pip install --no-config --python sys.executable --no-deps`.
3. Install the missing dependencies of scatterem: `cmcrameri`, `gdown`,
   `hdf5plugin`, `imageio`, `scikit-image`, `tqdm`, `warp-lang`.
4. Remove from the kernel venv each package that molab already has in
   `/usr/local/lib/python3.13/site-packages` (see the next paragraph).
5. Set `WARP_CACHE_PATH` to `/marimo/.molab_cache/warp`.

**molab trap.** The kernel venv `/tmp/uv-venv` comes before the system
site-packages on `sys.path`, but `uv pip` sees only the venv. Thus `uv pip
freeze` is empty, a constraints file made from it pins nothing, and step 3
put a second numpy (2.5.5), scipy, matplotlib, h5py and 23 other packages into
the venv, in front of the preinstalled ones. Step 4 removed these 27
packages before any notebook ran. torch was not touched. This was seen once,
in this session. Not tested: whether a plain `pip install` makes the same
shadow copies, and whether a constraints file built from
`importlib.metadata.distributions(path=["/usr/local/lib/python3.13/site-packages"])`
prevents them. The paths `/tmp/uv-venv` and `python3.13` are those of this
session and change when molab changes its Python version.

### How the notebooks ran

Each notebook ran top to bottom as `app.run()` in a child process of the molab
kernel (driver script `run_nb.py`, one process per run, output to a log file).
The driver saved the check rows, the step timings, the figure and the peak
memory. It sampled GPU memory with `nvidia-smi` (whole GPU, includes the Warp
memory pool) and host memory with `free -m` every second, and it read the
peak RSS of the process and `torch.cuda.max_memory_allocated()`. The GPU had
no other process before each run.

The switches were set by a copy of the notebook that changes one line
(`start_from = "raw"`, or `run_untilted = True`). All other settings are the
defaults of commit d3aae9d. The Hugging Face cache was shared between runs,
so only the first run of each dataset downloaded its files.

The raw paths of Figs. 5 and 6 ran twice. The first driver did not save the
block comparison; the second run (`fig5_raw2`, `fig6_raw2` below) did. Both
runs gave the same check tables and wall times within 0.1 min. The raw
paths of Figs. 5 and 6 read the same scan rows (0-63), so both read the same
1,302,928,496 bytes.

### Not tested

This run does not show four things that the preprint-day run must show:

1. The notebooks were not opened from GitHub on molab. Their text was
   uploaded through the kernel and run by the driver (ruling: do not open
   the private repository from molab).
2. The PEP 723 inline dependencies were not resolved. The wheels were
   installed by hand (see Install).
3. The versions in the tables come from the driver (`run_nb.py`), not from
   the header cell of the notebook. Whether the header cell ran was not checked; its output was
   not recorded.
4. The run did not start from a fresh session. The session was set up before
   the first notebook, and all runs shared its venv, Warp cache and Hugging
   Face cache.

The gate for these four items is the preprint-day run: open each notebook
from the public repository in a fresh molab session with no tokens, and let
molab resolve the inline dependencies.

## Summary

| notebook, path | wall time | peak GPU (nvidia-smi / torch) | peak RSS | download | check table |
|---|---|---|---|---|---|
| Fig. 7, default | 2.2 min | 5.6 / 1.4 GiB | 6.6 GiB | 527 MB | all ok; 3 rows loaded, not re-run |
| Fig. 7, `run_untilted = True` | 3.5 min | 5.6 / 1.4 GiB | 8.8 GiB | 842 MB | all ok; t0 and cmp rows computed |
| Fig. 5, default | 3.1 min | 31.7 / 10.4 GiB | 5.7 GiB | 149 MB | all ok |
| Fig. 5, raw (rows 0-63) | 3.4 min | 44.0 / 10.4 GiB | 6.1 GiB | 149 MB + 1.30 GB range reads | all ok |
| Fig. 6, default | 1.4 min | 44.4 / 14.9 GiB | 5.4 GiB | 244 MB | all ok |
| Fig. 6, raw (rows 0-63) | 1.7 min | 60.0 / 14.9 GiB | 5.7 GiB | 244 MB + 1.30 GB range reads | all ok |
| Fig. 4, default | 37.1 min | 25.7 / 24.3 GiB | 46.4 GiB | 303 MB | all ok; 3 rows loaded, not re-run |
| Fig. 4, raw (both ARINA scans) | 40.7 min | 29.4 / 24.3 GiB | 46.6 GiB | 3.48 GB | all ok; 3 rows loaded, not re-run |
| Fig. 4, CPU subset (GPU hidden, 20 cores; proxy, code of d3aae9d, see below) | 16.9 min | none | 56.5 GiB | 303 MB | all ok; 6 rows loaded, not re-run |

"All ok" means that no row has a status other than `ok`, `ok (...)`,
`loaded, not re-run` or `not a check`. The wall times agree with the local
runs of Tasks 7-9 (Fig. 4 38.5 min, Fig. 5 3.9 min, Fig. 6 1.7 min, Fig. 7
2.4-2.6 min on an RTX PRO 5000 Blackwell).

## Observations

- **Raw switches.** Fig. 4 raw: the peaks of both scans have the same count
  per pattern as the deposited lists for 100 % of the 102,400 patterns
  (ef 5,004,866 peaks, noef 5,245,745 peaks, both equal to the deposit). The
  driver made this comparison, not the notebook. Fig. 5 raw: 25,600
  patterns, same peak count for 99.996 % (one pattern has one peak fewer,
  194,381 against 194,382), largest offset difference 0.0016 px. The local
  run of Task 8 gave 100 %. The notebook wants at least 99 %. Fig. 6 raw:
  half A 99.992 % (two patterns differ), half B 100 %, largest offset
  difference 0.0003 px.
- **Fig. 7 `cmp/n-positions`.** molab gives 1,002,139, the same value as the
  deposit and as the local run (difference 0, tolerance 10). The tolerance of
  10 can stay; it covers the one-peak differences of the detection, which
  this path does not repeat.
- **Small float differences.** Some rows differ from the deposited 0.6.0
  value in the fifth or sixth digit. All are far inside the tolerances.
  There are two kinds:
  - The joint rows of Fig. 5 vary between runs on this one session. Fig. 5
    default gives `beam/joint/001` 4.21901 and `expl/joint/mean` 54.11984;
    both raw runs give 4.218205 and 54.11929, equal to the deposit. The
    cause is not known: run-to-run non-determinism of the joint refinement,
    or a difference between the default and the raw path. `expl/refined/mean`
    varies in the same way (55.68890 against 55.68931).
  - Some Fig. 4 and Fig. 7 rows are the same in every molab run but differ
    from the deposit (for example Fig. 7 `mis/tilt-median` 4.42138 against
    4.42139, Fig. 4 `crop/rep-median/scatterem_coarse_z0p25` 0.057405
    against 0.057387). The cause is not tested.
- **Memory.** The largest GPU use (60 GiB by `nvidia-smi`, Fig. 6 raw) is
  mostly the Warp memory pool; torch itself needs at most 24.3 GiB (Fig. 4).
  A run on a 48 GB GPU was not part of this test. Fig. 4 needs 46-47 GiB
  peak RSS on the GPU path and 56.5 GiB on the CPU path (code of d3aae9d);
  the machine's `used` memory (`free -m`) peaked higher, at 59.7 GiB (GPU
  path) and 69.4 GiB (CPU path). The molab GPU session had 160 GiB (observed in this
  session).
- **Log message.** Figs. 5 and 6 print "sigma_q = 0.01558 exceeds half the
  smallest shell gap ... clamped to 0.01374". This is a warning of
  scatterem 0.6.0, not an error; the check rows are ok.

## Step 3: CPU-only session (dropped)

Step 3 (CPU-only molab session) was dropped by the owner on 2026-12-02; the notebooks are tested on GPU only.

## CPU path: local proxy results

The two runs below are local proxies on GPU machines with the GPU hidden.
Neither is a result of a molab CPU session.

**Proxy 1, molab GPU session, code of d3aae9d.** The Fig. 4 default notebook
ran with `CUDA_VISIBLE_DEVICES` empty, so `pick()` selected the CPU. It took
16.9 min on 20 cores (match 8.1 + 8.4 min), and all rows are ok. Its peak
RSS was 56.5 GiB. The marimo documentation gives 4 CPUs and 32 GB RAM for a
molab session without a GPU, so this code would not fit such a session.

### Fig. 4 CPU path: memory fix

Measurement on 4 cores (code of d3aae9d, `ef` scan, 200 positions):

| step | peak RSS | resident after |
|---|---|---|
| peak lists loaded | 0.8 GiB | 0.8 GiB |
| 0.25° plan, one call of `build_orientation_plan` | 40.5 GiB | 12.4 GiB |
| match, `zone_chunk_size=4096` | 25.1 GiB | 12.5 GiB |

The plan holds 65,341 zones × 131 shells × 181 harmonics (complex64,
11.6 GB). The one-call build holds the beam-frame reflections of all zones
and two copies of the bank at once. The notebook also kept the plans of both
scans in its cache. These three items gave the 56.5 GiB.

The fix changes only `acom2d_repro/sb2se3.py`:

1. Build the 0.25° plan in chunks of 2,048 zones (`_build_plan_chunked`).
   It repeats the body of scatterem 0.6.0's `build_orientation_plan` and
   calls its internal functions. Each template depends on its own zone only.
   The bank is the same bit for bit: checked by hand at 0.25° (all fields
   equal) and by `test_chunked_plan_equals_one_call_build` at 3°.
2. Keep one fine plan in the CPU cache: building the plan of one scan drops
   the plan of the other (`test_cpu_cache_keeps_one_fine_plan`).
3. Match with `zone_chunk_size=1024` on the CPU instead of 4096. The
   orientations are the same bit for bit (200 patterns), and the match is
   faster on 4 cores (193 s against 259 s).

The GPU path also builds its 0.25° plan on the CPU, so it uses the chunked
build too; its bank is the same. scatterem 0.6.0 and the deposited data are
not changed.

**Proxy 2, local workstation, fixed code.** The Fig. 4 default notebook ran
with the GPU hidden (`CUDA_VISIBLE_DEVICES=`), on 4 cores
(`taskset -c 0-3`, `OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`; torch takes its
thread count from `OMP_NUM_THREADS`). The other cores carried a load of about 4 from other
users. Python 3.12.10, torch 2.15.0+cu132, scatterem 0.6.0.

| quantity | value |
|---|---|
| wall time | 15.5 min (plan + match: `ef` 7.3 min, `noef` 7.9 min) |
| peak RSS | 13.9 GiB (`/usr/bin/time` 14,572,572 kB) |
| check table | all ok; 6 rows loaded, not re-run |

The check rows are the same as those of proxy 1, except
`crop/rep-median/scatterem_coarse_z0p25`: 0.04610 against 0.04492 (want
0.04037, tolerance 0.02 for the CPU subset). Proxy 1, with the old code,
also differs from the reference value (0.04492). The cause of the difference
between the proxies is not tested: the code, the thread count (20 against 4)
and the machine load all changed between proxy 1 and proxy 2. The CPU
tolerance stays 0.02.

## Fig. 4 GPU re-run with the fixed code (local workstation)

Commit 5ca7902 changed the plan build of the GPU path too (chunked build,
same bank bit for bit). No molab GPU run used this code. So the Fig. 4
default path ran once more on the GPU, on the local workstation, not on molab.

| item | value |
|---|---|
| machine | local workstation, NVIDIA RTX PRO 5000 Blackwell (48 GB), 20 cores, 219 GB RAM |
| load before the run | `uptime` 0.62; GPU 2,255 MiB used (display), 0 %, no compute process |
| code | commit 5ca7902, `acom2d_repro` installed in editable mode |
| versions | Python 3.12.10, scatterem 0.6.0, torch 2.15.0+cu132, numpy 2.5.5, marimo 0.26.0, warp-lang 1.20.0 |
| run | `run_nb.py notebooks/fig4_sb2se3.py`, defaults, under `/usr/bin/time -v` |
| wall time | 38.7 min (match 0.25°: `ef` 17.6 min, `noef` 17.9 min) |
| peak GPU memory | 27.7 GiB by `nvidia-smi` (includes 2.2 GiB of the display); torch max allocated 24.3 GiB |
| peak RSS | 14.8 GiB (`/usr/bin/time` 15,524,560 kB) |
| check table | all ok: 32 rows ok, 3 rows loaded, not re-run |

The peak RSS fell from 46.4 GiB (molab, code of d3aae9d) to 14.8 GiB. The
torch peak is the same (24.3 GiB). 27 of 35 rows are equal to those of the
molab Fig. 4 default run. The other 8 differ in the fifth digit or later,
for example `crop/rep-median/scatterem_coarse_z0p25` 0.057387 (equal to the
deposit) against 0.057405 on molab. The full table is
"fig4_default_local_5ca7902" below. Its machine `used` value (78.1 GiB)
includes the processes of other users on the workstation.

## Full check tables

The columns are those of the notebooks' check rows. `want` is the deposited
scatterem 0.6.0 value; `paper` is the value printed in the paper.

### fig7_default

- status: finished; wall time 2.2 min
- GPU: NVIDIA RTX PRO 6000 Blackwell Server Edition
- versions: {'python': '3.13.11', 'scatterem': '0.6.0', 'torch': '2.11.0+cu130', 'torch_cuda': '13.0', 'numpy': '2.4.6', 'marimo': '0.25.2', 'warp': '1.20.0'}
- peak GPU memory (nvidia-smi): 5.6 GiB; torch max allocated 1.4 GiB
- peak host memory: process max RSS 6.6 GiB; machine 'used' (free -m) 6.4 GiB
- positions: whole field (crop rows 9-1012, 1,028,096 positions)
- download: 526604468
- steps (min): peaks (load) 0.0; ring calibration 0.7; plan search, match, Eq. (7) 1.2; misorientation, KAM 0.0; untilted scan (loaded), comparison 0.0

| name | got | want | paper | tol | status | input |
|---|---|---|---|---|---|---|
| peaks/n | 12,528,705 | 12,528,705 | - | 0 | ok (from deposited peaks) | counts of the peak lists only |
| peaks/median | 12 | 12 | 12 | 0 | ok (from deposited peaks) | counts of the peak lists only |
| peaks/p10 | 10 | 10 | 10 | 0 | ok (from deposited peaks) | counts of the peak lists only |
| peaks/p90 | 15 | 15 | 15 | 0 | ok (from deposited peaks) | counts of the peak lists only |
| cal/ring-max | 1.011 | 1.011 | within 1 | 0.005 | ok | ring calibration (step 4) |
| cal/ring/110 | 0.388082 | 0.388082 | 0.4 | 0.05 | ok | ring calibration (step 4) |
| cal/ring/211 | 1.011 | 1.011 | 1.0 | 0.05 | ok | ring calibration (step 4) |
| cal/ring/220 | 0.613227 | 0.613227 | 0.6 | 0.05 | ok | ring calibration (step 4) |
| cal/R0-min | 28.657 | 28.657 | 28.7 | 0.05 | ok | ring calibration (step 4) |
| cal/R0-max | 29.4724 | 29.4724 | 29.5 | 0.05 | ok | ring calibration (step 4) |
| cal/shell-check | -0.000596543 | -0.000596543 | -0.001 | 0.0005 | ok | this run |
| acom/n-patterns | 1,007,012 | 1,007,012 | 1,007,012 | 0 | ok (from deposited peaks) | counts of the peak lists only |
| plan/subsample | 3000 | 3000 | 3,000 | 0 | not a check: setting of the run | a setting of the run |
| plan/delta | 0.03 | 0.03 | 0.03 | 0 | ok | this run |
| plan/sigma_s | 0.02 | 0.02 | 0.02 | 0 | ok | this run |
| plan/omega | 0.25 | 0.25 | 0.25 | 0 | ok | this run |
| plan/explained | 91.9308 | 91.9308 | - | 0.05 | ok | this run |
| acom/n-zones | 778 | 778 | 778 | 0 | ok | this run |
| mis/gt10 | 1.26215 | 1.26215 | 1.3 | 0.05 | ok | this run |
| mis/noise-z | 0.117804 | 0.117804 | 0.12 | 0.005 | ok | this run |
| mis/tilt-median | 4.42138 | 4.42139 | 4 | 0.5 | ok | this run |
| mis/omega-z-p1 | -7.0804 | -7.0804 | - | 0.05 | ok | this run |
| mis/omega-z-p50 | -0.923109 | -0.923109 | - | 0.05 | ok | this run |
| mis/omega-z-p99 | 7.86118 | 7.86118 | - | 0.05 | ok | this run |
| mis/kam-z-median | 0.123625 | 0.123625 | - | 0.005 | ok | this run |
| t0/noise-z | 0.186099 | 0.186099 | 0.19 | 0.005 | loaded, not re-run | untilted scan (switch run_untilted) |
| t0/tilt-median | 8.37531 | 8.37531 | 8 | 0.5 | loaded, not re-run | untilted scan (switch run_untilted) |
| t0/kam-z-median | 0.197809 | 0.197809 | - | 0.005 | loaded, not re-run | untilted scan (switch run_untilted) |
| cmp/abs-diff-median | 0.156915 | 0.156915 | 0.16 | 0.005 | ok (against deposited untilted map) | this run's sum map against the untilted map |
| cmp/pearson | 0.997026 | 0.997026 | 0.997 | 0.0005 | ok (against deposited untilted map) | this run's sum map against the untilted map |
| cmp/offset | 0.0347896 | 0.0347881 | 0.03 | 0.005 | ok (against deposited untilted map) | this run's sum map against the untilted map |
| cmp/n-positions | 1,002,139 | 1,002,139 | - | 10 | ok (against deposited untilted map) | this run's sum map against the untilted map |

### fig7_untilted

- status: finished; wall time 3.5 min
- GPU: NVIDIA RTX PRO 6000 Blackwell Server Edition
- versions: {'python': '3.13.11', 'scatterem': '0.6.0', 'torch': '2.11.0+cu130', 'torch_cuda': '13.0', 'numpy': '2.4.6', 'marimo': '0.25.2', 'warp': '1.20.0'}
- peak GPU memory (nvidia-smi): 5.6 GiB; torch max allocated 1.4 GiB
- peak host memory: process max RSS 8.8 GiB; machine 'used' (free -m) 8.1 GiB
- positions: whole field (crop rows 9-1012, 1,028,096 positions)
- download: 842344088
- steps (min): peaks (load) 0.0; ring calibration 0.7; plan search, match, Eq. (7) 1.1; misorientation, KAM 0.0; untilted scan, comparison 1.6

| name | got | want | paper | tol | status | input |
|---|---|---|---|---|---|---|
| peaks/n | 12,528,705 | 12,528,705 | - | 0 | ok (from deposited peaks) | counts of the peak lists only |
| peaks/median | 12 | 12 | 12 | 0 | ok (from deposited peaks) | counts of the peak lists only |
| peaks/p10 | 10 | 10 | 10 | 0 | ok (from deposited peaks) | counts of the peak lists only |
| peaks/p90 | 15 | 15 | 15 | 0 | ok (from deposited peaks) | counts of the peak lists only |
| cal/ring-max | 1.011 | 1.011 | within 1 | 0.005 | ok | ring calibration (step 4) |
| cal/ring/110 | 0.388082 | 0.388082 | 0.4 | 0.05 | ok | ring calibration (step 4) |
| cal/ring/211 | 1.011 | 1.011 | 1.0 | 0.05 | ok | ring calibration (step 4) |
| cal/ring/220 | 0.613227 | 0.613227 | 0.6 | 0.05 | ok | ring calibration (step 4) |
| cal/R0-min | 28.657 | 28.657 | 28.7 | 0.05 | ok | ring calibration (step 4) |
| cal/R0-max | 29.4724 | 29.4724 | 29.5 | 0.05 | ok | ring calibration (step 4) |
| cal/shell-check | -0.000596543 | -0.000596543 | -0.001 | 0.0005 | ok | this run |
| acom/n-patterns | 1,007,012 | 1,007,012 | 1,007,012 | 0 | ok (from deposited peaks) | counts of the peak lists only |
| plan/subsample | 3000 | 3000 | 3,000 | 0 | not a check: setting of the run | a setting of the run |
| plan/delta | 0.03 | 0.03 | 0.03 | 0 | ok | this run |
| plan/sigma_s | 0.02 | 0.02 | 0.02 | 0 | ok | this run |
| plan/omega | 0.25 | 0.25 | 0.25 | 0 | ok | this run |
| plan/explained | 91.9308 | 91.9308 | - | 0.05 | ok | this run |
| acom/n-zones | 778 | 778 | 778 | 0 | ok | this run |
| mis/gt10 | 1.26215 | 1.26215 | 1.3 | 0.05 | ok | this run |
| mis/noise-z | 0.117804 | 0.117804 | 0.12 | 0.005 | ok | this run |
| mis/tilt-median | 4.42138 | 4.42139 | 4 | 0.5 | ok | this run |
| mis/omega-z-p1 | -7.0804 | -7.0804 | - | 0.05 | ok | this run |
| mis/omega-z-p50 | -0.923109 | -0.923109 | - | 0.05 | ok | this run |
| mis/omega-z-p99 | 7.86118 | 7.86118 | - | 0.05 | ok | this run |
| mis/kam-z-median | 0.123625 | 0.123625 | - | 0.005 | ok | this run |
| t0/noise-z | 0.186099 | 0.186099 | 0.19 | 0.005 | ok | untilted scan (switch run_untilted) |
| t0/tilt-median | 8.37532 | 8.37531 | 8 | 0.5 | ok | untilted scan (switch run_untilted) |
| t0/kam-z-median | 0.197809 | 0.197809 | - | 0.005 | ok | untilted scan (switch run_untilted) |
| cmp/abs-diff-median | 0.156915 | 0.156915 | 0.16 | 0.005 | ok | this run's sum map against the untilted map |
| cmp/pearson | 0.997026 | 0.997026 | 0.997 | 0.0005 | ok | this run's sum map against the untilted map |
| cmp/offset | 0.0347905 | 0.0347881 | 0.03 | 0.005 | ok | this run's sum map against the untilted map |
| cmp/n-positions | 1,002,139 | 1,002,139 | - | 10 | ok | this run's sum map against the untilted map |

### fig5_default

- status: finished; wall time 3.1 min
- GPU: NVIDIA RTX PRO 6000 Blackwell Server Edition
- versions: {'python': '3.13.11', 'scatterem': '0.6.0', 'torch': '2.11.0+cu130', 'torch_cuda': '13.0', 'numpy': '2.4.6', 'marimo': '0.25.2', 'warp': '1.20.0'}
- peak GPU memory (nvidia-smi): 31.7 GiB; torch max allocated 10.4 GiB
- peak host memory: process max RSS 5.7 GiB; machine 'used' (free -m) 5.2 GiB
- positions: whole scan (160,000 positions)
- download: 148662834
- steps (min): peaks 0.0; calibration (CPU) 0.2; plan search, match, Eq. (7) 0.4; joint refinement 2.3; explained fractions 0.0; harmonic averaging 0.1

| name | got | want | paper | tol | status | input |
|---|---|---|---|---|---|---|
| peaks/frac-ge4 | 86.9425 | 86.9425 | 87 | 0 | ok (from deposited peaks) | counts of the peak lists only |
| acom/n-patterns | 124,745 | 124,745 | 124,745 | 0 | ok (from deposited peaks) | counts of the peak lists only |
| cal/dk | 0.0038762 | 0.0038762 | 0.003876 | 5e-07 | ok | this run |
| cal/max-ring-residual | 0.441057 | 0.441057 | within 0.5 | 0.005 | ok | this run |
| plan/delta | 0.05 | 0.05 | 0.05 | 0 | ok | this run |
| plan/sigma_s | 0.12 | 0.12 | 0.12 | 0 | ok | this run |
| plan/omega | 0.75 | 0.75 | 0.75 | 0 | ok | this run |
| plan/explained | 93.9343 | 93.9343 | 93.9 | 0.05 | ok | this run |
| plan/explained-default | 89.8246 | 89.8246 | 89.8 | 0.05 | ok | this run |
| expl/coarse/median | 54.5455 | 54.5455 | 55 | 0.5 | ok | this run |
| expl/coarse/mean | 56.5738 | 56.5738 | - | 0.05 | ok | this run |
| expl/coarse/ge-half | 65.3806 | 65.3806 | 65 | 0.5 | ok | this run |
| expl/refined/median | 50 | 50 | 50 | 0.5 | ok | this run |
| expl/refined/mean | 55.6889 | 55.6889 | - | 0.05 | ok | this run |
| expl/refined/ge-half | 63.629 | 63.629 | 64 | 0.5 | ok | this run |
| expl/joint/median | 50 | 50 | 50 | 0.5 | ok | joint refinement (step 3b) |
| expl/joint/mean | 54.1198 | 54.1193 | - | 0.05 | ok | joint refinement (step 3b) |
| expl/joint/ge-half | 61.2393 | 61.2385 | 61 | 0.5 | ok | joint refinement (step 3b) |
| expl/random/mean | 2.42399 | 2.42399 | 2.4 | 0.05 | ok | this run |
| expl/random/ge-half | 0.710249 | 0.710249 | 0.7 | 0.05 | ok | this run |
| expl/coarse-k2/median | 83.3333 | 83.3333 | 83 | 0.5 | ok | this run |
| expl/coarse-k2/ge-half | 97.3041 | 97.3041 | 97 | 0.5 | ok | this run |
| expl/random-k2/mean | 4.8812 | 4.8812 | 4.9 | 0.05 | ok | this run |
| expl/random-k2/ge-half | 1.70027 | 1.70027 | 1.7 | 0.05 | ok | this run |
| beam/coarse/001 | 3.78131 | 3.78131 | 3.8 | 0.05 | ok | this run |
| beam/coarse/101 | 6.93575 | 6.93575 | 6.9 | 0.05 | ok | this run |
| beam/coarse/111 | 6.21748 | 6.21748 | 6.2 | 0.05 | ok | this run |
| beam/random/001 | 4.52 | 4.52 | 4.5 | 0.05 | not a check: fixed random draws | fixed random draws, no data |
| beam/random/101 | 9.2005 | 9.2005 | 9.2 | 0.05 | not a check: fixed random draws | fixed random draws, no data |
| beam/random/111 | 6.1425 | 6.1425 | 6.1 | 0.05 | not a check: fixed random draws | fixed random draws, no data |
| beam/map/001 | 4.19562 | 4.19562 | 4.2 | 0.05 | ok | this run |
| beam/map/101 | 10.8044 | 10.8044 | 10.8 | 0.05 | ok | this run |
| beam/map/111 | 7.98813 | 7.98813 | 8.0 | 0.05 | ok | this run |
| beam/refined/001 | 3.29713 | 3.29713 | 3.3 | 0.05 | ok | this run |
| beam/refined/101 | 6.45316 | 6.45316 | 6.5 | 0.05 | ok | this run |
| beam/refined/111 | 6.19263 | 6.19263 | 6.2 | 0.05 | ok | this run |
| beam/joint/001 | 4.21901 | 4.21821 | 4.2 | 0.05 | ok | joint refinement (step 3b) |
| beam/joint/101 | 7.22193 | 7.22193 | 7.2 | 0.05 | ok | joint refinement (step 3b) |
| beam/joint/111 | 6.12449 | 6.1253 | 6.1 | 0.05 | ok | joint refinement (step 3b) |

### fig5_raw2

- status: finished; wall time 3.4 min
- GPU: NVIDIA RTX PRO 6000 Blackwell Server Edition
- versions: {'python': '3.13.11', 'scatterem': '0.6.0', 'torch': '2.11.0+cu130', 'torch_cuda': '13.0', 'numpy': '2.4.6', 'marimo': '0.25.2', 'warp': '1.20.0'}
- peak GPU memory (nvidia-smi): 44.0 GiB; torch max allocated 10.4 GiB
- peak host memory: process max RSS 6.1 GiB; machine 'used' (free -m) 5.6 GiB
- positions: whole scan (160,000 positions)
- download: 148662834
- steps (min): peaks 0.4; calibration (CPU) 0.2; plan search, match, Eq. (7) 0.3; joint refinement 2.2; explained fractions 0.0; harmonic averaging 0.1

| name | got | want | paper | tol | status | input |
|---|---|---|---|---|---|---|
| peaks/frac-ge4 | 86.9425 | 86.9425 | 87 | 0 | ok (rows 0-63 detected here, other rows deposited) | counts of the peak lists only |
| acom/n-patterns | 124,745 | 124,745 | 124,745 | 0 | ok (rows 0-63 detected here, other rows deposited) | counts of the peak lists only |
| cal/dk | 0.0038762 | 0.0038762 | 0.003876 | 5e-07 | ok | this run |
| cal/max-ring-residual | 0.441057 | 0.441057 | within 0.5 | 0.005 | ok | this run |
| plan/delta | 0.05 | 0.05 | 0.05 | 0 | ok | this run |
| plan/sigma_s | 0.12 | 0.12 | 0.12 | 0 | ok | this run |
| plan/omega | 0.75 | 0.75 | 0.75 | 0 | ok | this run |
| plan/explained | 93.9343 | 93.9343 | 93.9 | 0.05 | ok | this run |
| plan/explained-default | 89.8246 | 89.8246 | 89.8 | 0.05 | ok | this run |
| expl/coarse/median | 54.5455 | 54.5455 | 55 | 0.5 | ok | this run |
| expl/coarse/mean | 56.5738 | 56.5738 | - | 0.05 | ok | this run |
| expl/coarse/ge-half | 65.3806 | 65.3806 | 65 | 0.5 | ok | this run |
| expl/refined/median | 50 | 50 | 50 | 0.5 | ok | this run |
| expl/refined/mean | 55.6893 | 55.6889 | - | 0.05 | ok | this run |
| expl/refined/ge-half | 63.629 | 63.629 | 64 | 0.5 | ok | this run |
| expl/joint/median | 50 | 50 | 50 | 0.5 | ok | joint refinement (step 3b) |
| expl/joint/mean | 54.1193 | 54.1193 | - | 0.05 | ok | joint refinement (step 3b) |
| expl/joint/ge-half | 61.2385 | 61.2385 | 61 | 0.5 | ok | joint refinement (step 3b) |
| expl/random/mean | 2.42399 | 2.42399 | 2.4 | 0.05 | ok | this run |
| expl/random/ge-half | 0.710249 | 0.710249 | 0.7 | 0.05 | ok | this run |
| expl/coarse-k2/median | 83.3333 | 83.3333 | 83 | 0.5 | ok | this run |
| expl/coarse-k2/ge-half | 97.3041 | 97.3041 | 97 | 0.5 | ok | this run |
| expl/random-k2/mean | 4.8812 | 4.8812 | 4.9 | 0.05 | ok | this run |
| expl/random-k2/ge-half | 1.70027 | 1.70027 | 1.7 | 0.05 | ok | this run |
| beam/coarse/001 | 3.78131 | 3.78131 | 3.8 | 0.05 | ok | this run |
| beam/coarse/101 | 6.93575 | 6.93575 | 6.9 | 0.05 | ok | this run |
| beam/coarse/111 | 6.21748 | 6.21748 | 6.2 | 0.05 | ok | this run |
| beam/random/001 | 4.52 | 4.52 | 4.5 | 0.05 | not a check: fixed random draws | fixed random draws, no data |
| beam/random/101 | 9.2005 | 9.2005 | 9.2 | 0.05 | not a check: fixed random draws | fixed random draws, no data |
| beam/random/111 | 6.1425 | 6.1425 | 6.1 | 0.05 | not a check: fixed random draws | fixed random draws, no data |
| beam/map/001 | 4.19562 | 4.19562 | 4.2 | 0.05 | ok | this run |
| beam/map/101 | 10.8044 | 10.8044 | 10.8 | 0.05 | ok | this run |
| beam/map/111 | 7.98813 | 7.98813 | 8.0 | 0.05 | ok | this run |
| beam/refined/001 | 3.29713 | 3.29713 | 3.3 | 0.05 | ok | this run |
| beam/refined/101 | 6.45316 | 6.45316 | 6.5 | 0.05 | ok | this run |
| beam/refined/111 | 6.19263 | 6.19263 | 6.2 | 0.05 | ok | this run |
| beam/joint/001 | 4.21821 | 4.21821 | 4.2 | 0.05 | ok | joint refinement (step 3b) |
| beam/joint/101 | 7.22193 | 7.22193 | 7.2 | 0.05 | ok | joint refinement (step 3b) |
| beam/joint/111 | 6.1253 | 6.1253 | 6.1 | 0.05 | ok | joint refinement (step 3b) |

### fig6_default

- status: finished; wall time 1.4 min
- GPU: NVIDIA RTX PRO 6000 Blackwell Server Edition
- versions: {'python': '3.13.11', 'scatterem': '0.6.0', 'torch': '2.11.0+cu130', 'torch_cuda': '13.0', 'numpy': '2.4.6', 'marimo': '0.25.2', 'warp': '1.20.0'}
- peak GPU memory (nvidia-smi): 44.4 GiB; torch max allocated 14.9 GiB
- peak host memory: process max RSS 5.4 GiB; machine 'used' (free -m) 4.9 GiB
- positions: whole scan (160,000 positions)
- download: 243550713
- steps (min): calibration (CPU) 0.2; raw match 0.1; harmonic averaging (full counts) 0.1; split-half test (with search) 0.9

| name | got | want | paper | tol | status | input |
|---|---|---|---|---|---|---|
| split/n-eval-test | 65,252 | 65,252 | 65,252 | 0 | ok (from deposited peaks) | counts of the peak lists only |
| split/raw-unindexed | 20.2216 | 20.2216 | 20 | 0.5 | ok (from deposited peaks) | counts of the peak lists only |
| split/nlstem-coverage | 98.4491 | 98.4491 | - | 0.5 | ok (from deposited peaks) | counts of the peak lists only |
| split/held-out/harm | 3.6996 | 3.6996 | 3.70 | 0.005 | ok | this run |
| split/held-out/raw | 3.47692 | 3.47692 | 3.48 | 0.005 | ok | this run |
| split/held-out/nlstem | 3.54694 | 3.54694 | 3.55 | 0.005 | ok | this run |
| split/held-out/mrf | 3.49634 | 3.49634 | 3.50 | 0.005 | ok | this run |
| split/held-out/random | 0.173272 | 0.173272 | 0.17 | 0.005 | ok | this run |
| split/random-frac | 0.0241004 | 0.0241004 | - | 0.0005 | ok | this run |
| split/ge-half/raw | 56.5572 | 56.5572 | 57 | 0.5 | ok | this run |
| split/ge-half/harm | 61.3597 | 61.3597 | 61 | 0.5 | ok | this run |
| split/all/harm | 3.42367 | 3.42367 | 3.42 | 0.005 | ok | this run |
| split/all/raw | 2.77383 | 2.77383 | 2.77 | 0.005 | ok | this run |
| split/choice/harm-h | 0.3 | 0.3 | - | 0 | ok | this run |
| split/choice/harm-low | 1 | 1 | - | 0 | ok | this run |
| split/choice/mrf-beta | 0.05 | 0.05 | - | 0 | ok | this run |
| split/choice/nlstem-low | 1 | 1 | - | 0 | ok | this run |

### fig6_raw2

- status: finished; wall time 1.7 min
- GPU: NVIDIA RTX PRO 6000 Blackwell Server Edition
- versions: {'python': '3.13.11', 'scatterem': '0.6.0', 'torch': '2.11.0+cu130', 'torch_cuda': '13.0', 'numpy': '2.4.6', 'marimo': '0.25.2', 'warp': '1.20.0'}
- peak GPU memory (nvidia-smi): 60.0 GiB; torch max allocated 14.9 GiB
- peak host memory: process max RSS 5.7 GiB; machine 'used' (free -m) 5.3 GiB
- positions: whole scan (160,000 positions)
- download: 243550713
- steps (min): raw block: thinning and detection 0.4; calibration (CPU) 0.2; raw match 0.1; harmonic averaging (full counts) 0.1; split-half test (with search) 0.9

| name | got | want | paper | tol | status | input |
|---|---|---|---|---|---|---|
| split/n-eval-test | 65,252 | 65,252 | 65,252 | 0 | ok (from deposited peaks) | counts of the peak lists only |
| split/raw-unindexed | 20.2216 | 20.2216 | 20 | 0.5 | ok (from deposited peaks) | counts of the peak lists only |
| split/nlstem-coverage | 98.4491 | 98.4491 | - | 0.5 | ok (from deposited peaks) | counts of the peak lists only |
| split/held-out/harm | 3.6996 | 3.6996 | 3.70 | 0.005 | ok | this run |
| split/held-out/raw | 3.47692 | 3.47692 | 3.48 | 0.005 | ok | this run |
| split/held-out/nlstem | 3.54694 | 3.54694 | 3.55 | 0.005 | ok | this run |
| split/held-out/mrf | 3.49634 | 3.49634 | 3.50 | 0.005 | ok | this run |
| split/held-out/random | 0.173272 | 0.173272 | 0.17 | 0.005 | ok | this run |
| split/random-frac | 0.0241004 | 0.0241004 | - | 0.0005 | ok | this run |
| split/ge-half/raw | 56.5572 | 56.5572 | 57 | 0.5 | ok | this run |
| split/ge-half/harm | 61.3597 | 61.3597 | 61 | 0.5 | ok | this run |
| split/all/harm | 3.42367 | 3.42367 | 3.42 | 0.005 | ok | this run |
| split/all/raw | 2.77383 | 2.77383 | 2.77 | 0.005 | ok | this run |
| split/choice/harm-h | 0.3 | 0.3 | - | 0 | ok | this run |
| split/choice/harm-low | 1 | 1 | - | 0 | ok | this run |
| split/choice/mrf-beta | 0.05 | 0.05 | - | 0 | ok | this run |
| split/choice/nlstem-low | 1 | 1 | - | 0 | ok | this run |

### fig4_default

- status: finished; wall time 37.1 min
- GPU: NVIDIA RTX PRO 6000 Blackwell Server Edition
- versions: {'python': '3.13.11', 'scatterem': '0.6.0', 'torch': '2.11.0+cu130', 'torch_cuda': '13.0', 'numpy': '2.4.6', 'marimo': '0.25.2', 'warp': '1.20.0'}
- peak GPU memory (nvidia-smi): 25.7 GiB; torch max allocated 24.3 GiB
- peak host memory: process max RSS 46.4 GiB; machine 'used' (free -m) 59.7 GiB
- positions: whole scan (102,400 positions per scan)
- download: 302728976
- steps (min): ef: peaks 0.0; ef: calibration 0.3; ef: match 0.25 deg 17.4; noef: peaks 0.0; noef: calibration 0.3; noef: match 0.25 deg 17.5; analysis (both scans) 1.3

| name | got | want | paper | tol | status | input |
|---|---|---|---|---|---|---|
| crop/n-positions | 10,000 | 10,000 | 10,000 | 0 | ok | this run |
| peaks-median/ef | 47 | 47 | 47 | 0 | ok | this run |
| dk/ef | 0.0169823 | 0.0169823 | 0.016982 | 5e-07 | ok | this run |
| ell/ef | 0.655085 | 0.655085 | 0.66 | 0.005 | ok | this run |
| dk-rel-unc/ef | 0.00306641 | 0.00306641 | 0.003 | 0.0005 | ok | this run |
| shells-n/grid-0.01 | 131 | 131 | 131 | 0 | ok | this run |
| crop/expl/scatterem_coarse_z0p25/ef | 66.335 | 66.335 | 66.3 | 0.05 | ok | this run |
| crop/expl/scatterem_coarse_z0p25/noef | 61.8465 | 61.8465 | 61.8 | 0.05 | ok | this run |
| crop/expl/py4dstem_matched/ef | 59.1505 | 59.1505 | 59.2 | 1e-06 | ok | this run scores the deposited py4DSTEM / pyxem orientations |
| crop/expl/pyxem/ef | 28.5776 | 28.5776 | 28.6 | 1e-06 | ok | this run scores the deposited py4DSTEM / pyxem orientations |
| crop/rep-1deg/scatterem_coarse_z0p25 | 95.45 | 95.45 | 95 | 0.5 | ok | this run |
| crop/rep-median/scatterem_coarse_z0p25 | 0.0574047 | 0.0573871 | 0.06 | 0.005 | ok | this run |
| crop/rep-1deg/py4dstem_matched | 74.8 | 74.8 | 75 | 1e-06 | ok | this run scores the deposited py4DSTEM / pyxem orientations |
| crop/rep-median/py4dstem_matched | 0.0571687 | 0.0571687 | 0.06 | 1e-06 | ok | this run scores the deposited py4DSTEM / pyxem orientations |
| crop/rep-1deg/pyxem | 52.43 | 52.43 | 52 | 1e-06 | ok | this run scores the deposited py4DSTEM / pyxem orientations |
| crop/prec/scatterem_coarse_z0p25/in_plane/median | 0.0284406 | 0.0284406 | 0.03 | 0.005 | ok | this run |
| crop/prec/scatterem_coarse_z0p25/in_plane/p75 | 0.0533971 | 0.0533971 | 0.05 | 0.005 | ok | this run |
| crop/prec/scatterem_coarse_z0p25/tilt/p75 | 0.352874 | 0.352874 | 0.35 | 0.005 | ok | this run |
| crop/rep-median/scatterem_refined | 0.100029 | 0.100029 | 0.10 | 0.005 | loaded, not re-run | deposited Eq. (7) result, scored by this run |
| crop/rep-median/scatterem_pp | 0.879466 | 0.879466 | 1.33 | 0.005 | loaded, not re-run | deposited joint (Eq. (8)) result, scored by this run |
| crop/expl/scatterem_pp/ef | 57.4896 | 57.4896 | 56.4 | 0.05 | loaded, not re-run | deposited joint (Eq. (8)) result, scored by this run |
| beam-near-a-grains | 42 | 42 | 42 | 1 | ok | this run |
| bend-grains-total | 44 | 44 | 44 | 1 | ok | this run |
| bend-n-grains | 44 | 44 | 44 | 1 | ok | this run |
| bend-frac-in-grains | 76.7383 | 76.7383 | 77 | 0.5 | ok | this run |
| bend-grod-median | 2.11677 | 2.11677 | 2.1 | 0.05 | ok | this run |
| bend-grod-p90 | 5.89779 | 5.89779 | 5.9 | 0.05 | ok | this run |
| bend-conc | 0.739035 | 0.739035 | 0.74 | 0.005 | ok | this run |
| bend-conc-random | 0.336896 | 0.336896 | 0.34 | 0.005 | ok | this run |
| bend-elev | 2.17161 | 2.17162 | 2.2 | 0.05 | ok | this run |
| bend-axis-c-grains | 32 | 32 | 32 | 1 | ok | this run |
| bend-axis-b-grains | 12 | 12 | 12 | 1 | ok | this run |
| bend-axis-agree-10 | 93.0233 | 93.0233 | 93 | 0.5 | ok | this run |
| bend-pairs | 43 | 43 | 43 | 1 | ok | this run |
| bend-axis-agree-median | 1.43611 | 1.43633 | 1.4 | 0.05 | ok | this run |

### fig4_raw

- status: finished; wall time 40.7 min
- GPU: NVIDIA RTX PRO 6000 Blackwell Server Edition
- versions: {'python': '3.13.11', 'scatterem': '0.6.0', 'torch': '2.11.0+cu130', 'torch_cuda': '13.0', 'numpy': '2.4.6', 'marimo': '0.25.2', 'warp': '1.20.0'}
- peak GPU memory (nvidia-smi): 29.4 GiB; torch max allocated 24.3 GiB
- peak host memory: process max RSS 46.6 GiB; machine 'used' (free -m) 59.6 GiB
- positions: whole scan (102,400 positions per scan)
- download: 3480347192
- steps (min): ef: peaks 1.8; ef: calibration 0.3; ef: match 0.25 deg 17.4; noef: peaks 1.8; noef: calibration 0.3; noef: match 0.25 deg 17.5; analysis (both scans) 1.3

| name | got | want | paper | tol | status | input |
|---|---|---|---|---|---|---|
| crop/n-positions | 10,000 | 10,000 | 10,000 | 0 | ok | this run |
| peaks-median/ef | 47 | 47 | 47 | 0 | ok | this run |
| dk/ef | 0.0169823 | 0.0169823 | 0.016982 | 5e-07 | ok | this run |
| ell/ef | 0.655085 | 0.655085 | 0.66 | 0.005 | ok | this run |
| dk-rel-unc/ef | 0.00306641 | 0.00306641 | 0.003 | 0.0005 | ok | this run |
| shells-n/grid-0.01 | 131 | 131 | 131 | 0 | ok | this run |
| crop/expl/scatterem_coarse_z0p25/ef | 66.335 | 66.335 | 66.3 | 0.05 | ok | this run |
| crop/expl/scatterem_coarse_z0p25/noef | 61.8465 | 61.8465 | 61.8 | 0.05 | ok | this run |
| crop/expl/py4dstem_matched/ef | 59.1505 | 59.1505 | 59.2 | 1e-06 | ok | this run scores the deposited py4DSTEM / pyxem orientations |
| crop/expl/pyxem/ef | 28.5776 | 28.5776 | 28.6 | 1e-06 | ok | this run scores the deposited py4DSTEM / pyxem orientations |
| crop/rep-1deg/scatterem_coarse_z0p25 | 95.45 | 95.45 | 95 | 0.5 | ok | this run |
| crop/rep-median/scatterem_coarse_z0p25 | 0.0574047 | 0.0573871 | 0.06 | 0.005 | ok | this run |
| crop/rep-1deg/py4dstem_matched | 74.8 | 74.8 | 75 | 1e-06 | ok | this run scores the deposited py4DSTEM / pyxem orientations |
| crop/rep-median/py4dstem_matched | 0.0571687 | 0.0571687 | 0.06 | 1e-06 | ok | this run scores the deposited py4DSTEM / pyxem orientations |
| crop/rep-1deg/pyxem | 52.43 | 52.43 | 52 | 1e-06 | ok | this run scores the deposited py4DSTEM / pyxem orientations |
| crop/prec/scatterem_coarse_z0p25/in_plane/median | 0.0284406 | 0.0284406 | 0.03 | 0.005 | ok | this run |
| crop/prec/scatterem_coarse_z0p25/in_plane/p75 | 0.0533971 | 0.0533971 | 0.05 | 0.005 | ok | this run |
| crop/prec/scatterem_coarse_z0p25/tilt/p75 | 0.352874 | 0.352874 | 0.35 | 0.005 | ok | this run |
| crop/rep-median/scatterem_refined | 0.100029 | 0.100029 | 0.10 | 0.005 | loaded, not re-run | deposited Eq. (7) result, scored by this run |
| crop/rep-median/scatterem_pp | 0.879466 | 0.879466 | 1.33 | 0.005 | loaded, not re-run | deposited joint (Eq. (8)) result, scored by this run |
| crop/expl/scatterem_pp/ef | 57.4896 | 57.4896 | 56.4 | 0.05 | loaded, not re-run | deposited joint (Eq. (8)) result, scored by this run |
| beam-near-a-grains | 42 | 42 | 42 | 1 | ok | this run |
| bend-grains-total | 44 | 44 | 44 | 1 | ok | this run |
| bend-n-grains | 44 | 44 | 44 | 1 | ok | this run |
| bend-frac-in-grains | 76.7383 | 76.7383 | 77 | 0.5 | ok | this run |
| bend-grod-median | 2.11677 | 2.11677 | 2.1 | 0.05 | ok | this run |
| bend-grod-p90 | 5.89779 | 5.89779 | 5.9 | 0.05 | ok | this run |
| bend-conc | 0.739035 | 0.739035 | 0.74 | 0.005 | ok | this run |
| bend-conc-random | 0.336896 | 0.336896 | 0.34 | 0.005 | ok | this run |
| bend-elev | 2.17161 | 2.17162 | 2.2 | 0.05 | ok | this run |
| bend-axis-c-grains | 32 | 32 | 32 | 1 | ok | this run |
| bend-axis-b-grains | 12 | 12 | 12 | 1 | ok | this run |
| bend-axis-agree-10 | 93.0233 | 93.0233 | 93 | 0.5 | ok | this run |
| bend-pairs | 43 | 43 | 43 | 1 | ok | this run |
| bend-axis-agree-median | 1.43611 | 1.43633 | 1.4 | 0.05 | ok | this run |

### fig4_cpu_proxy

- status: finished; wall time 16.9 min
- versions: {'python': '3.13.11', 'scatterem': '0.6.0', 'torch': '2.11.0+cu130', 'torch_cuda': '13.0', 'numpy': '2.4.6', 'marimo': '0.25.2', 'warp': '1.20.0'}
- peak GPU memory (nvidia-smi): 0.0 GiB; torch max allocated 0.0 GiB
- peak host memory: process max RSS 56.5 GiB; machine 'used' (free -m) 69.4 GiB
- positions: stride-2 points of crop grid rows 50-51 (200 positions per scan)
- download: 302728976
- steps (min): ef: peaks 0.0; ef: calibration 0.0; ef: match 0.25 deg 8.1; noef: peaks 0.0; noef: calibration 0.0; noef: match 0.25 deg 8.4; analysis (both scans) 0.1

| name | got | want | tol | status |
|---|---|---|---|---|
| peaks-median/ef | 47 | 47 | 0 | ok |
| dk/ef | 0.0169823 | 0.0169823 | 5e-07 | loaded, not re-run |
| ell/ef | 0.655085 | 0.655085 | 0.005 | loaded, not re-run |
| dk-rel-unc/ef | 0.00306641 | 0.00306641 | 0.0005 | loaded, not re-run |
| shells-n/grid-0.01 | 131 | 131 | 0 | ok |
| crop/n-positions | 200 | 200 | 0 | ok |
| crop/expl/scatterem_coarse_z0p25/ef | 73.9439 | 73.9439 | 0.05 | ok |
| crop/expl/py4dstem_matched/ef | 61.7682 | 61.7682 | 1e-06 | ok |
| crop/expl/pyxem/ef | 37.0873 | 37.0873 | 1e-06 | ok |
| crop/expl/scatterem_pp/ef | 62.8634 | 62.8634 | 0.05 | loaded, not re-run |
| crop/expl/scatterem_coarse_z0p25/noef | 70.2258 | 70.2258 | 0.05 | ok |
| crop/rep-1deg/scatterem_coarse_z0p25 | 97 | 97 | 0.5 | ok |
| crop/rep-1deg/py4dstem_matched | 84 | 84 | 1e-06 | ok |
| crop/rep-1deg/pyxem | 68.5 | 68.5 | 1e-06 | ok |
| crop/rep-median/scatterem_coarse_z0p25 | 0.0449195 | 0.040367 | 0.02 | ok |
| crop/rep-median/py4dstem_matched | 0.0593607 | 0.0593607 | 1e-06 | ok |
| crop/rep-median/scatterem_refined | 0.0682329 | 0.0682329 | 0.02 | loaded, not re-run |
| crop/rep-median/scatterem_pp | 0.7647 | 0.7647 | 0.02 | loaded, not re-run |
| crop/prec/scatterem_coarse_z0p25/in_plane/median | 0.0258034 | 0.0258034 | 0.02 | ok |
| crop/prec/scatterem_coarse_z0p25/in_plane/p75 | 0.0561417 | 0.0561416 | 0.02 | ok |
| crop/prec/scatterem_coarse_z0p25/tilt/p75 | 0.291092 | 0.291092 | 0.02 | ok |
| subset/slot0-within-0.05deg | 99.75 | 100 | 1 | ok |


### fig4_cpu_local_4cores (proxy 2, fixed code, local workstation)

- status: finished; wall time 15.5 min
- versions: {'python': '3.12.10', 'scatterem': '0.6.0', 'torch': '2.15.0+cu132', 'torch_cuda': '13.2', 'numpy': '2.5.5', 'marimo': '0.26.0', 'warp': '1.20.0'}
- peak GPU memory (nvidia-smi): 2.2 GiB; torch max allocated 0.0 GiB
- peak host memory: process max RSS 13.9 GiB; machine 'used' (free -m) 77.7 GiB
- positions: stride-2 points of crop grid rows 50-51 (200 positions per scan)
- download: 302728976
- steps (min): ef: peaks 0.0; ef: calibration 0.0; ef: match 0.25 deg 7.3; noef: peaks 0.0; noef: calibration 0.0; noef: match 0.25 deg 7.9; analysis (both scans) 0.1

| name | got | want | tol | status |
|---|---|---|---|---|
| peaks-median/ef | 47 | 47 | 0 | ok |
| dk/ef | 0.0169823 | 0.0169823 | 5e-07 | loaded, not re-run |
| ell/ef | 0.655085 | 0.655085 | 0.005 | loaded, not re-run |
| dk-rel-unc/ef | 0.00306641 | 0.00306641 | 0.0005 | loaded, not re-run |
| shells-n/grid-0.01 | 131 | 131 | 0 | ok |
| crop/n-positions | 200 | 200 | 0 | ok |
| crop/expl/scatterem_coarse_z0p25/ef | 73.9439 | 73.9439 | 0.05 | ok |
| crop/expl/py4dstem_matched/ef | 61.7682 | 61.7682 | 1e-06 | ok |
| crop/expl/pyxem/ef | 37.0873 | 37.0873 | 1e-06 | ok |
| crop/expl/scatterem_pp/ef | 62.8634 | 62.8634 | 0.05 | loaded, not re-run |
| crop/expl/scatterem_coarse_z0p25/noef | 70.2258 | 70.2258 | 0.05 | ok |
| crop/rep-1deg/scatterem_coarse_z0p25 | 97 | 97 | 0.5 | ok |
| crop/rep-1deg/py4dstem_matched | 84 | 84 | 1e-06 | ok |
| crop/rep-1deg/pyxem | 68.5 | 68.5 | 1e-06 | ok |
| crop/rep-median/scatterem_coarse_z0p25 | 0.0460951 | 0.040367 | 0.02 | ok |
| crop/rep-median/py4dstem_matched | 0.0593607 | 0.0593607 | 1e-06 | ok |
| crop/rep-median/scatterem_refined | 0.0682329 | 0.0682329 | 0.02 | loaded, not re-run |
| crop/rep-median/scatterem_pp | 0.7647 | 0.7647 | 0.02 | loaded, not re-run |
| crop/prec/scatterem_coarse_z0p25/in_plane/median | 0.0258034 | 0.0258034 | 0.02 | ok |
| crop/prec/scatterem_coarse_z0p25/in_plane/p75 | 0.0561417 | 0.0561416 | 0.02 | ok |
| crop/prec/scatterem_coarse_z0p25/tilt/p75 | 0.291092 | 0.291092 | 0.02 | ok |
| subset/slot0-within-0.05deg | 99.75 | 100 | 1 | ok |

### fig4_default_local_5ca7902 (fixed code, local workstation GPU)

- status: finished; wall time 38.7 min
- GPU: NVIDIA RTX PRO 5000 Blackwell
- versions: {'python': '3.12.10', 'scatterem': '0.6.0', 'torch': '2.15.0+cu132', 'torch_cuda': '13.2', 'numpy': '2.5.5', 'marimo': '0.26.0', 'warp': '1.20.0'}
- peak GPU memory (nvidia-smi): 27.7 GiB; torch max allocated 24.3 GiB
- peak host memory: process max RSS 14.8 GiB; machine 'used' (free -m) 78.1 GiB
- positions: whole scan (102,400 positions per scan)
- download: 302728976
- steps (min): ef: peaks 0.0; ef: calibration 0.5; ef: match 0.25 deg 17.6; noef: peaks 0.0; noef: calibration 0.5; noef: match 0.25 deg 17.9; analysis (both scans) 2.1

| name | got | want | paper | tol | status | input |
|---|---|---|---|---|---|---|
| crop/n-positions | 10,000 | 10,000 | 10,000 | 0 | ok | this run |
| peaks-median/ef | 47 | 47 | 47 | 0 | ok | this run |
| dk/ef | 0.0169823 | 0.0169823 | 0.016982 | 5e-07 | ok | this run |
| ell/ef | 0.655085 | 0.655085 | 0.66 | 0.005 | ok | this run |
| dk-rel-unc/ef | 0.00306641 | 0.00306641 | 0.003 | 0.0005 | ok | this run |
| shells-n/grid-0.01 | 131 | 131 | 131 | 0 | ok | this run |
| crop/expl/scatterem_coarse_z0p25/ef | 66.335 | 66.335 | 66.3 | 0.05 | ok | this run |
| crop/expl/scatterem_coarse_z0p25/noef | 61.8465 | 61.8465 | 61.8 | 0.05 | ok | this run |
| crop/expl/py4dstem_matched/ef | 59.1505 | 59.1505 | 59.2 | 1e-06 | ok | this run scores the deposited py4DSTEM / pyxem orientations |
| crop/expl/pyxem/ef | 28.5776 | 28.5776 | 28.6 | 1e-06 | ok | this run scores the deposited py4DSTEM / pyxem orientations |
| crop/rep-1deg/scatterem_coarse_z0p25 | 95.45 | 95.45 | 95 | 0.5 | ok | this run |
| crop/rep-median/scatterem_coarse_z0p25 | 0.0573871 | 0.0573871 | 0.06 | 0.005 | ok | this run |
| crop/rep-1deg/py4dstem_matched | 74.8 | 74.8 | 75 | 1e-06 | ok | this run scores the deposited py4DSTEM / pyxem orientations |
| crop/rep-median/py4dstem_matched | 0.0571687 | 0.0571687 | 0.06 | 1e-06 | ok | this run scores the deposited py4DSTEM / pyxem orientations |
| crop/rep-1deg/pyxem | 52.43 | 52.43 | 52 | 1e-06 | ok | this run scores the deposited py4DSTEM / pyxem orientations |
| crop/prec/scatterem_coarse_z0p25/in_plane/median | 0.0284406 | 0.0284406 | 0.03 | 0.005 | ok | this run |
| crop/prec/scatterem_coarse_z0p25/in_plane/p75 | 0.0533971 | 0.0533971 | 0.05 | 0.005 | ok | this run |
| crop/prec/scatterem_coarse_z0p25/tilt/p75 | 0.352874 | 0.352874 | 0.35 | 0.005 | ok | this run |
| crop/rep-median/scatterem_refined | 0.100029 | 0.100029 | 0.10 | 0.005 | loaded, not re-run | deposited Eq. (7) result, scored by this run |
| crop/rep-median/scatterem_pp | 0.879466 | 0.879466 | 1.33 | 0.005 | loaded, not re-run | deposited joint (Eq. (8)) result, scored by this run |
| crop/expl/scatterem_pp/ef | 57.4896 | 57.4896 | 56.4 | 0.05 | loaded, not re-run | deposited joint (Eq. (8)) result, scored by this run |
| beam-near-a-grains | 42 | 42 | 42 | 1 | ok | this run |
| bend-grains-total | 44 | 44 | 44 | 1 | ok | this run |
| bend-n-grains | 44 | 44 | 44 | 1 | ok | this run |
| bend-frac-in-grains | 76.7383 | 76.7383 | 77 | 0.5 | ok | this run |
| bend-grod-median | 2.11677 | 2.11677 | 2.1 | 0.05 | ok | this run |
| bend-grod-p90 | 5.89779 | 5.89779 | 5.9 | 0.05 | ok | this run |
| bend-conc | 0.739035 | 0.739035 | 0.74 | 0.005 | ok | this run |
| bend-conc-random | 0.336896 | 0.336896 | 0.34 | 0.005 | ok | this run |
| bend-elev | 2.17162 | 2.17162 | 2.2 | 0.05 | ok | this run |
| bend-axis-c-grains | 32 | 32 | 32 | 1 | ok | this run |
| bend-axis-b-grains | 12 | 12 | 12 | 1 | ok | this run |
| bend-axis-agree-10 | 93.0233 | 93.0233 | 93 | 0.5 | ok | this run |
| bend-pairs | 43 | 43 | 43 | 1 | ok | this run |
| bend-axis-agree-median | 1.43633 | 1.43633 | 1.4 | 0.05 | ok | this run |
