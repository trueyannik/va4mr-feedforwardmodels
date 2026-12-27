"""Cost of each reliability score: seconds per group, measured one group at a time.

For ``--n`` groups spread evenly over a manifest, times

- the model's forward pass (GPU) and, for order stability, the second (reversed) pass;
- each score family on one CPU core: confidence, depth vs. point map, multi-view
  agreement, the feature-matching scores without the two-view reference (SIFT,
  matching, epipolar check, images-only baseline: they share the matches), and the
  two-view reference on top (8-point and 5-point RANSAC).

The scoring times in ``scores.json`` of the main run are not usable for this: they
were measured with one worker per group on a shared machine.

Writes ``<out>/timing_groups.csv`` (per group) and ``<out>/timing.json`` (medians),
and prints the summary.

Example (on the GPU box, with nothing else running):
    python scripts/time_scores.py --manifest results/manifests/wp2_distractor.jsonl --out results/stability/timing
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"  # before numpy is imported: one CPU core for the scores

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from va4mr.data.groups import SequenceCache, load_group, read_manifest  # noqa: E402
from va4mr.data.tum import DEFAULT_DATA_ROOT  # noqa: E402
from va4mr.models import build_model  # noqa: E402
from va4mr.provenance import git_state  # noqa: E402
from va4mr.scores.image_scores import image_scores  # noqa: E402
from va4mr.scores.model_scores import confidence_scores, depth_point_scores, multiview_scores  # noqa: E402
from va4mr.scores.order_stability import order_disagreement, reverse_group  # noqa: E402


def timed(fn, *a, **kw) -> float:
    t0 = time.perf_counter()
    fn(*a, **kw)
    return time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--model", default="vggt", choices=["vggt", "pi3", "oracle"])
    ap.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    ap.add_argument("--n", type=int, default=30, help="number of groups, spread evenly over the manifest")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    try:
        import torch

        torch.set_num_threads(1)
        cuda = torch.cuda.is_available()
    except ImportError:
        torch, cuda = None, False

    specs = read_manifest(args.manifest)
    pick = np.unique(np.linspace(0, len(specs) - 1, min(args.n, len(specs))).round().astype(int))
    specs = [specs[i] for i in pick]
    model = build_model(args.model)
    seqs = SequenceCache(args.data_root)

    warm = load_group(specs[0], seqs)  # first passes include CUDA start-up: not counted
    model.predict(warm)
    model.predict(reverse_group(warm))

    rows = []
    for spec in specs:
        group = load_group(spec, seqs)
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        fwd = model.predict(group)
        t_fwd_wall = time.perf_counter() - t0
        peak_fwd = torch.cuda.max_memory_allocated() / 2**30 if cuda else np.nan
        t0 = time.perf_counter()
        rev = model.predict(reverse_group(group))
        t_rev_wall = time.perf_counter() - t0
        S = group.size
        med = lambda p: np.median(np.asarray(p.depth, dtype=np.float64).reshape(S, -1), axis=1)  # noqa: E731
        t_stab = timed(lambda: order_disagreement(fwd.w2c, rev.w2c[::-1], med(fwd), med(rev)[::-1]))
        t_match = timed(image_scores, fwd, group.images, two_view=False)
        t_all = timed(image_scores, fwd, group.images, two_view=True)
        rows.append({
            "group_id": spec.group_id,
            "n_views": S,
            "forward_gpu_s": fwd.extras.get("runtime_s", np.nan),  # model call only
            "forward_wall_s": t_fwd_wall,  # with preprocessing and the copy to the CPU
            "reverse_gpu_s": rev.extras.get("runtime_s", np.nan),
            "reverse_wall_s": t_rev_wall,
            "stability_compare_s": t_stab,
            "confidence_s": timed(confidence_scores, fwd),
            "depth_point_s": timed(depth_point_scores, fwd),
            "multiview_s": timed(multiview_scores, fwd),
            "matching_epipolar_s": t_match,  # SIFT + matching + epipolar check + images-only baseline
            "two_view_reference_s": max(t_all - t_match, 0.0),  # 8-point and 5-point RANSAC on the same matches
            "gpu_peak_gb": peak_fwd,
        })
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "timing_groups.csv", index=False, float_format="%.4f")
    num = df.drop(columns=["group_id"])
    summary = {
        "manifest": args.manifest, "model": args.model, "n_groups": len(df),
        "median": num.median().round(4).to_dict(),
        "q10": num.quantile(0.1).round(4).to_dict(), "q90": num.quantile(0.9).round(4).to_dict(),
        "cpu_threads": 1, "host": platform.node(), "cpu": platform.processor() or platform.machine(),
        "gpu": torch.cuda.get_device_name() if cuda else None,
        "torch": torch.__version__ if torch else None, "repo": git_state(),
    }
    (out / "timing.json").write_text(json.dumps(summary, indent=2))
    print("\nmedian seconds per group (CPU scores on one core):")
    print(num.median().round(3).to_string())


if __name__ == "__main__":
    main()
