"""Order stability: run a model on every group twice (given order, reversed order).

For each group of a manifest the model sees the same images in the given order and in
reverse order. The disagreement of the two results is a training-free reliability
score (``va4mr.scores.order_stability``). Predictions are not stored: only the poses,
intrinsics and per-view median depths of both passes, which is all the score needs.

Writes to ``--out``:

- ``stability_groups.csv``: per group the ``stab_*`` scores, and the pose errors of
  both passes against ground truth (``*_fwd``: given order, as in the main run;
  ``*_rev``: reversed order). A distractor in first position is in last position in
  the reversed pass.
- ``poses.npz``: ``group_ids``, ``n_views`` and, padded with NaN to the largest group,
  ``w2c_fwd``, ``w2c_rev``, ``K_fwd``, ``K_rev``, ``depth_median_fwd``,
  ``depth_median_rev``. The ``*_rev`` arrays are already back in the given view order.
  The scores can be recomputed from this file without a GPU.
- ``run.json``: settings and code version.

Re-running skips groups that are already in the CSV (``--overwrite`` starts again).

Example (on the GPU box):
    python scripts/run_order_stability.py --manifest results/manifests/wp2_distractor.jsonl \
        --model vggt --out results/stability/vggt_distractor
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from va4mr.data.groups import SequenceCache, load_group, read_manifest
from va4mr.data.tum import DEFAULT_DATA_ROOT
from va4mr.metrics import pose_metrics
from va4mr.models import build_model
from va4mr.provenance import git_state
from va4mr.scores import order_stability
from va4mr.scores.order_stability import order_disagreement, reverse_group

POSE_KEYS = ("w2c_fwd", "w2c_rev", "K_fwd", "K_rev", "depth_median_fwd", "depth_median_rev")
ERR_KEYS = ("auc30", "auc15", "auc5", "rre_mean", "rre_median", "rte_mean", "rte_median", "ate_rmse")


def save_poses(path: Path, store: dict[str, dict[str, np.ndarray]]) -> None:
    ids = list(store)
    n = np.array([store[g]["w2c_fwd"].shape[0] for g in ids], dtype=np.int64)
    smax = int(n.max()) if len(n) else 0
    arrays: dict[str, np.ndarray] = {"group_ids": np.array(ids, dtype=str), "n_views": n}
    for key in POSE_KEYS:
        tail = store[ids[0]][key].shape[1:] if ids else ()
        a = np.full((len(ids), smax, *tail), np.nan)
        for k, g in enumerate(ids):
            a[k, : n[k]] = store[g][key]
        arrays[key] = a
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def load_poses(path: Path) -> dict[str, dict[str, np.ndarray]]:
    with np.load(path) as z:
        ids, n = z["group_ids"], z["n_views"]
        return {str(g): {key: z[key][k, : n[k]] for key in POSE_KEYS} for k, g in enumerate(ids)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--model", default="vggt", choices=["vggt", "pi3", "oracle"])
    ap.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-baseline-rel", type=float, default=0.03,
                    help="translation directions count from this baseline, relative to the median predicted depth")
    ap.add_argument("--rot-deg", type=float, default=0.0, help="oracle only: rotation noise (to test the script)")
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--limit", type=int, default=None, help="only the first N groups (smoke test)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    csv_path, npz_path = out / "stability_groups.csv", out / "poses.npz"
    specs = read_manifest(args.manifest)
    if args.limit:
        specs = specs[: args.limit]

    rows: dict[str, dict] = {}
    store: dict[str, dict[str, np.ndarray]] = {}
    if not args.overwrite and csv_path.exists() and npz_path.exists():
        store = load_poses(npz_path)
        rows = {r["group_id"]: r for r in pd.read_csv(csv_path).to_dict("records") if r["group_id"] in store}
        store = {g: store[g] for g in rows}
    todo = [s for s in specs if s.group_id not in rows]
    print(f"{len(specs)} groups in manifest, {len(todo)} to run")

    def flush() -> None:
        if not rows:
            return
        order = [s.group_id for s in specs if s.group_id in rows]
        pd.DataFrame([rows[g] for g in order]).to_csv(csv_path, index=False)
        save_poses(npz_path, {g: store[g] for g in order})

    if args.model == "oracle":
        from va4mr.models import OracleModel, OracleNoise

        model = OracleModel(OracleNoise(rot_deg=args.rot_deg))
    else:
        model = build_model(args.model)
    seqs = SequenceCache(args.data_root)
    t_start = time.perf_counter()
    for k, spec in enumerate(tqdm(todo, desc=f"{args.model} x2")):
        group = load_group(spec, seqs)
        S = group.size
        fwd = model.predict(group)
        rev = model.predict(reverse_group(group))
        back = slice(None, None, -1)  # reversed pass -> given view order
        p = {
            "w2c_fwd": np.asarray(fwd.w2c, dtype=np.float64),
            "w2c_rev": np.asarray(rev.w2c, dtype=np.float64)[back],
            "K_fwd": np.asarray(fwd.K, dtype=np.float64),
            "K_rev": np.asarray(rev.K, dtype=np.float64)[back],
            "depth_median_fwd": np.median(np.asarray(fwd.depth, dtype=np.float64).reshape(S, -1), axis=1),
            "depth_median_rev": np.median(np.asarray(rev.depth, dtype=np.float64).reshape(S, -1), axis=1)[back],
        }
        scores, _ = order_disagreement(p["w2c_fwd"], p["w2c_rev"], p["depth_median_fwd"], p["depth_median_rev"],
                                       min_baseline_rel=args.min_baseline_rel)
        m = np.asarray(group.eval_mask, dtype=bool)
        e_fwd, _ = pose_metrics(p["w2c_fwd"][m], group.c2w[m])
        e_rev, _ = pose_metrics(p["w2c_rev"][m], group.c2w[m])
        rows[spec.group_id] = {
            "group_id": spec.group_id,
            "sequence": spec.sequence,
            "scenario": spec.scenario,
            "n_views_model": S,
            **scores,
            **{f"{key}_fwd": e_fwd[key] for key in ERR_KEYS},
            **{f"{key}_rev": e_rev[key] for key in ERR_KEYS},
            "runtime_fwd_s": fwd.extras.get("runtime_s", np.nan),
            "runtime_rev_s": rev.extras.get("runtime_s", np.nan),
        }
        store[spec.group_id] = p
        if (k + 1) % args.save_every == 0:
            flush()
    flush()

    info = {
        "model": args.model,
        "checkpoint": getattr(model, "checkpoint", None),
        "manifest": str(args.manifest),
        "min_baseline_rel": args.min_baseline_rel,
        "n_groups_manifest": len(specs),
        "n_groups_run": len(todo),
        "total_s": time.perf_counter() - t_start,
        "host": platform.node(),
        "repo": git_state(),
        # these two files may be untracked when the run happens: record exactly what ran
        "sha256": {Path(f).name: hashlib.sha256(Path(f).read_bytes()).hexdigest()
                   for f in (__file__, order_stability.__file__)},
    }
    if args.model == "vggt":
        try:
            from importlib.metadata import distribution

            direct_url = json.loads(distribution("vggt").read_text("direct_url.json") or "{}")
            info["vggt_commit"] = direct_url.get("vcs_info", {}).get("commit_id")
        except Exception:
            pass
    try:
        import torch

        info["torch"] = torch.__version__
        info["gpu"] = torch.cuda.get_device_name() if torch.cuda.is_available() else None
    except ImportError:
        pass
    (out / "run.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
