"""Remove each image of a group in turn and run the model again (all single removals).

``run_view_removal.py`` only re-runs the model for the images its rules pick. This
script covers every image, so that any other removal rule can be evaluated afterwards
without a GPU: look up the row of the image the rule picks.

Writes ``<out>/leave_one_out.csv`` (one row per group and removed image: errors of the
remaining true images before and after, the removed image's labels and its predicted
focal length in the full run) and ``<out>/run.json``.

Example (on the GPU box): the groups with a distractor in first position
    python scripts/run_leave_one_out.py --manifest results/manifests/wp2_distractor.jsonl \
        --where distractor_pos=first --out results/removal/vggt_distractor_first_loo
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_view_removal import ERR_KEYS, errors, select_views  # noqa: E402

from va4mr.data.groups import SequenceCache, load_group, read_manifest  # noqa: E402
from va4mr.data.tum import DEFAULT_DATA_ROOT  # noqa: E402
from va4mr.models import build_model  # noqa: E402
from va4mr.provenance import git_state  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--where", default=None, help="only groups whose info has key=value, e.g. distractor_pos=first")
    ap.add_argument("--model", default="vggt", choices=["vggt", "pi3", "oracle"])
    ap.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    specs = read_manifest(args.manifest)
    if args.where:
        key, val = args.where.split("=", 1)
        specs = [s for s in specs if str(s.info.get(key)) == val]
    if args.limit:
        specs = specs[: args.limit]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(specs)} groups")

    model = build_model(args.model)
    seqs = SequenceCache(args.data_root)
    rows, n_passes, t0 = [], 0, time.perf_counter()
    for spec in tqdm(specs, desc=f"{args.model} leave-one-out"):
        group = load_group(spec, seqs)
        S = group.size
        full = model.predict(group)
        n_passes += 1
        gt_depth = np.stack([full.transform.apply_depth(x) for x in group.depth])
        mask = np.asarray(group.eval_mask, dtype=bool)
        e_full = errors(full.w2c, full.depth, group.c2w, gt_depth, mask)
        focal = full.K[:, [0, 1], [0, 1]]
        for v in range(S):
            keep = np.array([i for i in range(S) if i != v])
            sub = select_views(group, keep)
            pred = model.predict(sub)
            n_passes += 1
            before = errors(full.w2c[keep], full.depth[keep], group.c2w[keep], gt_depth[keep], mask[keep])
            after = errors(pred.w2c, pred.depth, sub.c2w, gt_depth[keep], mask[keep])
            info = group.view_info[v]
            rows.append({
                "group_id": spec.group_id, "sequence": spec.sequence, "scenario": spec.scenario,
                **{f"info_{k}": x for k, x in spec.info.items()
                   if k in ("base_group", "distractor_kind", "distractor_pos", "blur_mode", "blur_px")},
                "n_views_model": S, "removed_view": v,
                "removed_is_distractor": bool(info.get("is_distractor", False)),
                "removed_blur_px": float(info.get("blur_px", 0.0)),
                "fx_full": float(focal[v, 0]), "fy_full": float(focal[v, 1]),
                "auc30_full": e_full["auc30"], "abs_rel_group_full": e_full["abs_rel_group"],
                **{f"{k}_before": before[k] for k in ERR_KEYS}, **{f"{k}_after": after[k] for k in ERR_KEYS},
                "n_eval_kept": int(mask[keep].sum()),
            })
    pd.DataFrame(rows).to_csv(out / "leave_one_out.csv", index=False)
    info = {"model": args.model, "manifest": str(args.manifest), "where": args.where, "n_groups": len(specs),
            "n_forward_passes": n_passes, "total_s": time.perf_counter() - t0, "repo": git_state()}
    (out / "run.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
