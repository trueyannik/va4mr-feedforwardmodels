"""Collect the predicted cameras of cached predictions in one small file.

Reads poses and intrinsics from the ``.npz`` files written by ``run_inference.py`` and
writes them to one file per model, which is small enough for git. The camera-only
experiments (``evaluate_focal_spread.py``, ``compare_epipolar_summaries.py``) start from
these files and need no GPU.

Example (on the GPU machine, after ``run_inference.py`` for all manifests):
    python scripts/collect_cameras.py --pred-dirs outputs/preds/vggt_* --out results/cameras/vggt.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from va4mr.cameras import save_cameras


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred-dirs", nargs="+", type=Path, required=True, help="folders with <group_id>.npz predictions")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    cameras = {}
    for folder in args.pred_dirs:
        for file in sorted(folder.glob("*.npz")):
            with np.load(file) as z:
                cameras[file.stem] = (z["w2c"], z["K"])
    if not cameras:
        raise SystemExit("no predictions found")
    save_cameras(args.out, cameras)
    print(f"wrote the cameras of {len(cameras)} groups to {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
