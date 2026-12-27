"""Remove the least reliable image of a group and run the model again.

The step after failure detection: if a per-image score points at one image, does the
reconstruction of the others improve without it? For every group of a manifest:

1. run the model on all images (the given-order pass of the main run);
2. for each removal rule, pick the image the rule rates least reliable;
3. run the model again without that image;
4. compare the errors of the *remaining* true images before and after.

Rules (per-image scores of the main run, ``scores_views.csv``; a score that could not
be computed counts as least reliable):

- ``epipolar``: lowest share of feature matches that agree with the predicted cameras
  (``epi_inlier``);
- ``focal``: focal length furthest from the group's median (from the prediction);
- ``epipolar_focal``: worst average rank of the two;
- ``support``: no other image confirms its depth (``mv_support``);
- ``confidence``: lowest median point confidence (``pconf_median``);
- ``matches``, ``sharpness``: images only (fewest matches with the best partner; least
  sharp);
- ``order``: the image whose relative poses change most when the model is run in
  reverse order (order stability, one extra pass);
- ``oracle``: the image that really was disturbed (the distractor, or the one blurred
  image); only for groups with exactly one such image. Upper reference;
- ``random``: a random image (seeded per group). Lower reference.

Writes ``<out>/removal.csv`` (one row per group and rule) and ``<out>/run.json``.
Re-running skips finished groups.

Example (on the GPU box):
    python scripts/run_view_removal.py --manifest results/manifests/wp2_distractor.jsonl \
        --scores results/wp3/vggt_distractor/scores_views.csv --out results/removal/vggt_distractor
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
import zlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from tqdm import tqdm

from va4mr.data.groups import GroupData, SequenceCache, load_group, read_manifest
from va4mr.data.tum import DEFAULT_DATA_ROOT
from va4mr.metrics import depth_metrics, pose_metrics
from va4mr.models import build_model
from va4mr.provenance import git_state
from va4mr.scores.order_stability import order_disagreement, reverse_group

# per-image columns of scores_views.csv -> +1 if higher means more reliable
SCORE_RULES = {"epipolar": ("epi_inlier", +1), "support": ("mv_support", +1), "confidence": ("pconf_median", +1),
               "matches": ("in_matches", +1), "sharpness": ("in_sharpness", +1)}
RULES = ["epipolar", "focal", "epipolar_focal", "support", "confidence", "matches", "sharpness", "order", "oracle",
         "random"]
ERR_KEYS = ("auc30", "rre_median", "rte_median", "ate_rmse", "abs_rel_group")


def select_views(group: GroupData, idx: np.ndarray) -> GroupData:
    """The group restricted to the views ``idx`` (images and ground truth alike)."""
    return replace(
        group,
        images=[group.images[i] for i in idx],
        depth=group.depth[idx],
        K=group.K[idx],
        c2w=group.c2w[idx],
        eval_mask=np.asarray(group.eval_mask)[idx],
        view_info=[group.view_info[i] for i in idx],
    )


def least_reliable(reliability: np.ndarray) -> int:
    """Index of the least reliable view; NaN counts as least reliable; the first one wins a tie."""
    r = np.where(np.isfinite(reliability), reliability, -np.inf)
    return int(np.argmin(r))


def choose(rule_scores: dict[str, np.ndarray], focal: np.ndarray, view_info: list[dict], rng) -> dict[str, int | None]:
    """The view each rule removes (None: the rule does not apply to this group)."""
    S = len(focal)
    rel: dict[str, np.ndarray] = dict(rule_scores)
    f = np.asarray(focal, dtype=np.float64)
    rel["focal"] = -np.abs(f - np.median(f)) / np.median(f)
    picks: dict[str, int | None] = {name: least_reliable(rel[name]) for name in rel}
    if "epipolar" in rel:
        ranks = [rankdata(np.where(np.isfinite(rel[n]), rel[n], -np.inf)) for n in ("epipolar", "focal")]
        picks["epipolar_focal"] = int(np.argmin(np.mean(ranks, axis=0)))
    disturbed = [k for k, v in enumerate(view_info) if v.get("is_distractor") or float(v.get("blur_px", 0.0)) > 0]
    picks["oracle"] = disturbed[0] if len(disturbed) == 1 else None
    picks["random"] = int(rng.integers(S))
    return picks


def errors(w2c: np.ndarray, depth: np.ndarray, gt_c2w: np.ndarray, gt_depth: np.ndarray, mask: np.ndarray) -> dict:
    """Pose and depth errors over the evaluated views (same definitions as the main run)."""
    m = np.asarray(mask, dtype=bool)
    e, _ = pose_metrics(w2c[m], gt_c2w[m])
    d, _ = depth_metrics(depth[m], gt_depth[m])
    return {**{k: e[k] for k in ("auc30", "rre_median", "rte_median", "ate_rmse")}, "abs_rel_group": d["abs_rel_group"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--scores", required=True, help="scores_views.csv of the main run for this manifest")
    ap.add_argument("--model", default="vggt", choices=["vggt", "pi3", "oracle"])
    ap.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--limit", type=int, default=None, help="only the first N groups (smoke test)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "removal.csv"
    specs = read_manifest(args.manifest)
    if args.limit:
        specs = specs[: args.limit]
    sv = pd.read_csv(args.scores).sort_values(["group_id", "view"])
    by_group = {g: d for g, d in sv.groupby("group_id", sort=False)}

    rows: list[dict] = []
    if not args.overwrite and csv_path.exists():
        rows = pd.read_csv(csv_path).to_dict("records")
    done = {r["group_id"] for r in rows}
    todo = [s for s in specs if s.group_id not in done]
    print(f"{len(specs)} groups in manifest, {len(todo)} to run")

    model = build_model(args.model)
    seqs = SequenceCache(args.data_root)
    n_passes = 0
    t_start = time.perf_counter()
    for k, spec in enumerate(tqdm(todo, desc=f"{args.model} removal")):
        group = load_group(spec, seqs)
        S = group.size
        d = by_group.get(spec.group_id)
        if d is None or len(d) != S or d.view.tolist() != list(range(S)):
            raise SystemExit(f"{spec.group_id}: scores for {0 if d is None else len(d)} views, group has {S}")
        full = model.predict(group)
        n_passes += 1
        gt_depth = np.stack([full.transform.apply_depth(x) for x in group.depth])
        mask = np.asarray(group.eval_mask, dtype=bool)
        e_full = errors(full.w2c, full.depth, group.c2w, gt_depth, mask)

        rule_scores = {name: sign * d[col].to_numpy(dtype=float) for name, (col, sign) in SCORE_RULES.items() if col in d}
        focal = full.K[:, [0, 1], [0, 1]].mean(axis=1)
        rev = model.predict(reverse_group(group))  # order stability per view
        n_passes += 1
        med = lambda p: np.median(np.asarray(p.depth, dtype=np.float64).reshape(S, -1), axis=1)  # noqa: E731
        _, stab = order_disagreement(full.w2c, rev.w2c[::-1], med(full), med(rev)[::-1])
        rule_scores["order"] = -stab["stab_pose"]
        rng = np.random.default_rng([0, zlib.crc32(spec.group_id.encode())])
        picks = choose(rule_scores, focal, group.view_info, rng)

        after: dict[int, dict] = {}  # removed view -> errors before / after on the remaining views
        for v in sorted({p for p in picks.values() if p is not None}):
            keep = np.array([i for i in range(S) if i != v])
            sub = select_views(group, keep)
            pred = model.predict(sub)
            n_passes += 1
            before = errors(full.w2c[keep], full.depth[keep], group.c2w[keep], gt_depth[keep], mask[keep])
            now = errors(pred.w2c, pred.depth, sub.c2w, gt_depth[keep], mask[keep])
            after[v] = {**{f"{key}_before": before[key] for key in ERR_KEYS}, **{f"{key}_after": now[key] for key in ERR_KEYS},
                        "n_eval_kept": int(mask[keep].sum())}
        for rule in RULES:
            v = picks.get(rule)
            if v is None:
                continue
            info = group.view_info[v]
            rows.append({
                "group_id": spec.group_id, "sequence": spec.sequence, "scenario": spec.scenario,
                **{f"info_{key}": val for key, val in spec.info.items()
                   if key in ("base_group", "distractor_kind", "distractor_pos", "blur_mode", "blur_px")},
                "n_views_model": S, "rule": rule, "removed_view": v,
                "removed_is_distractor": bool(info.get("is_distractor", False)),
                "removed_blur_px": float(info.get("blur_px", 0.0)),
                "auc30_full": e_full["auc30"], "abs_rel_group_full": e_full["abs_rel_group"],
                **after[v],
            })
        if (k + 1) % args.save_every == 0:
            pd.DataFrame(rows).to_csv(csv_path, index=False)
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    info = {
        "model": args.model, "checkpoint": getattr(model, "checkpoint", None), "manifest": str(args.manifest),
        "scores": str(args.scores), "rules": RULES, "n_groups_manifest": len(specs), "n_groups_run": len(todo),
        "n_forward_passes": n_passes, "total_s": time.perf_counter() - t_start, "host": platform.node(),
        "repo": git_state(), "sha256": {Path(__file__).name: hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
    }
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
