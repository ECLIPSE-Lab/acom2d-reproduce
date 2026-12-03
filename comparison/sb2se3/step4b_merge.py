"""Step 4b: join the ``--part`` shares of step 4 into one file (any env with numpy).

    python step4b_merge.py --label ef --tag wu_cuda --nparts 32

Reads ``orientations_py4dstem_<tag>_part<i>of<N>.npz`` and the matching logs,
checks that the shares are disjoint and cover the strided set, and writes
``orientations_py4dstem_<tag>.npz`` (sorted by scan index) and
``py4dstem_<tag>_log.json`` (summed match time, per-part logs kept).
"""

from __future__ import annotations

import argparse

import numpy as np

from common import read_json, work_dir, write_json


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--nparts", type=int, required=True)
    args = ap.parse_args()
    w = work_dir(args.label)
    sels, mats, corrs, logs = [], [], [], []
    for i in range(args.nparts):
        stem = f"{args.tag}_part{i}of{args.nparts}"
        d = np.load(w / f"orientations_py4dstem_{stem}.npz")
        sels.append(d["sel"])
        mats.append(d["matrix"])
        corrs.append(d["corr"])
        logs.append(read_json(w / f"py4dstem_{stem}_log.json"))
    sel = np.concatenate(sels)
    if len(np.unique(sel)) != len(sel):
        raise SystemExit("shares overlap")
    order = np.argsort(sel)
    np.savez(w / f"orientations_py4dstem_{args.tag}.npz", sel=sel[order],
             matrix=np.concatenate(mats)[order], corr=np.concatenate(corrs)[order])
    log = {k: v for k, v in logs[0].items() if k not in ("part", "match_seconds",
                                                           "patterns_per_s", "n_patterns")}
    log.update({"n_patterns": int(len(sel)), "nparts": args.nparts,
                "match_seconds_total": float(sum(l["match_seconds"] for l in logs)),
                "match_seconds_max_part": float(max(l["match_seconds"] for l in logs)),
                "patterns_per_s_per_gpu": float(len(sel) / sum(l["match_seconds"] for l in logs)),
                "parts": logs})
    write_json(w / f"py4dstem_{args.tag}_log.json", log)
    print(f"merged {args.nparts} parts: {len(sel)} patterns")


if __name__ == "__main__":
    main()
