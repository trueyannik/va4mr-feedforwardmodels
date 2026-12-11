"""Create the WP2 scenario manifests (CPU only; needs the TUM sequences).

Examples:
    # overlap: fixed-stride candidates at many strides, sampled evenly per overlap bin
    python scripts/make_scenarios.py overlap --sequences fr1_xyz fr1_desk \
        --out results/manifests/wp2_overlap.jsonl

    # isolated: larger strides, keep groups in which some view overlaps no other view
    python scripts/make_scenarios.py isolated --sequences fr1_room fr2_desk \
        --out results/manifests/wp2_isolated.jsonl

    # blur / distractor: variants of base groups taken from the WP1 manifest
    python scripts/make_scenarios.py blur --bases results/manifests/wp1_clean.jsonl \
        --out results/manifests/wp2_blur.jsonl
    python scripts/make_scenarios.py distractor --bases results/manifests/wp1_clean.jsonl \
        --out results/manifests/wp2_distractor.jsonl

Blur and distractor pick the same base groups for the same ``--per-seq`` and
``--seed``. Next to each manifest, ``<name>.meta.json`` records the arguments,
per-bin counts and the code version.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from tqdm import tqdm

from va4mr.data.groups import SequenceCache, SequenceOverlap, read_manifest, write_manifest
from va4mr.data.scenarios import (
    BLUR_LENGTHS,
    BLUR_MODES,
    DISTRACTOR_KINDS,
    DISTRACTOR_POSITIONS,
    ISOLATED_STRIDES,
    OVERLAP_EDGES,
    OVERLAP_STRIDES,
    UNRELATED_POOL,
    blur_groups,
    distractor_groups,
    isolated_groups,
    overlap_groups,
    select_bases,
)
from va4mr.data.tum import DEFAULT_DATA_ROOT
from va4mr.provenance import git_state


def _overlap_worker(name: str, args: argparse.Namespace, position: int):
    seqs = SequenceCache(args.data_root)
    seq = seqs[name]

    def progress(it):  # silent when logged to a file (parallel bars would garble the log)
        return tqdm(it, desc=f"overlap {name}", position=position, leave=False, disable=None)

    return overlap_groups(
        seq, SequenceOverlap(seq), size=args.size, strides=tuple(args.strides), step=args.step,
        edges=tuple(args.edges), per_bin=args.per_bin, max_shared=args.max_shared, seed=args.seed,
        progress=progress,
    )


def _isolated_worker(name: str, args: argparse.Namespace, position: int):
    seqs = SequenceCache(args.data_root)
    seq = seqs[name]

    def progress(it):
        return tqdm(it, desc=f"isolated {name}", position=position, leave=False, disable=None)

    return isolated_groups(
        seq, SequenceOverlap(seq), size=args.size, strides=tuple(args.strides), step=args.step,
        max_best=args.max_best, per_seq=args.per_seq, max_shared=args.max_shared, seed=args.seed,
        progress=progress,
    )


def _distractor_worker(bases, args: argparse.Namespace):
    seqs = SequenceCache(args.data_root)
    name = bases[0].sequence
    return distractor_groups(
        bases, seqs, {name: SequenceOverlap(seqs[name])}, kinds=tuple(args.kinds),
        positions=tuple(args.positions), unrelated_pool=tuple(args.pool), min_gap_s=args.min_gap,
        max_overlap=args.max_overlap, seed=args.seed,
    )


def cmd_overlap(args: argparse.Namespace) -> tuple[list, dict]:
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(_overlap_worker, name, args, k) for k, name in enumerate(args.sequences)]
        results = []
        for name, f in zip(args.sequences, futures):
            results.append(f.result())
            print(f"overlap {name}: {len(results[-1][0])} groups")
    specs, stats = [], {}
    for name, (s, st) in zip(args.sequences, results):
        specs += s
        stats[name] = st
    print("\ncandidates / selected per overlap_min bin:")
    for name, st in stats.items():
        cells = "  ".join(f"{b}: {st['candidates'][b]:4d}/{st['selected'][b]:2d}" for b in st["candidates"])
        print(f"  {name:28s} {cells}")
    return specs, stats


def cmd_isolated(args: argparse.Namespace) -> tuple[list, dict]:
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(_isolated_worker, name, args, k) for k, name in enumerate(args.sequences)]
        specs, stats = [], {}
        for name, f in zip(args.sequences, futures):
            s, st = f.result()
            specs += s
            stats[name] = st
            print(f"isolated {name}: {st['candidates']} candidates, {st['selected']} selected")
    return specs, stats


def _bases(args: argparse.Namespace):
    bases = select_bases(read_manifest(args.bases), per_seq=args.per_seq, max_shared=args.max_shared, seed=args.seed)
    print(f"{len(bases)} base groups: {dict(Counter(b.sequence for b in bases))}")
    return bases


def cmd_blur(args: argparse.Namespace) -> tuple[list, dict]:
    bases = _bases(args)
    specs = blur_groups(bases, lengths=tuple(args.lengths), modes=tuple(args.modes), seed=args.seed)
    return specs, {"bases": len(bases), "per_sequence": dict(Counter(b.sequence for b in bases))}


def cmd_distractor(args: argparse.Namespace) -> tuple[list, dict]:
    bases = _bases(args)
    by_seq = defaultdict(list)
    for b in bases:
        by_seq[b.sequence].append(b)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(_distractor_worker, group, args) for group in by_seq.values()]
        results = [f.result() for f in futures]
    specs, no_hard = [], {}
    for s, st in results:
        specs += s
        no_hard.update(st["no_hard_distractor"])
    if no_hard:
        print(f"bases without a hard distractor (overlap < {args.max_overlap}): {no_hard}")
    return specs, {"bases": len(bases), "per_sequence": dict(Counter(b.sequence for b in bases)),
                   "no_hard_distractor": no_hard}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="scenario", required=True)

    def common(p):
        p.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--workers", type=int, default=None, help="processes (default: one per CPU)")
        p.add_argument("--out", required=True)

    def bases(p):
        p.add_argument("--bases", required=True, help="manifest with clean groups to perturb (e.g. WP1)")
        p.add_argument("--per-seq", type=int, default=10, help="base groups per sequence")
        p.add_argument("--max-shared", type=int, default=0, help="frames two base groups may share")

    p = sub.add_parser("overlap", help="groups binned by ground-truth overlap")
    common(p)
    p.add_argument("--sequences", nargs="+", required=True)
    p.add_argument("--size", type=int, default=8)
    p.add_argument("--strides", type=int, nargs="+", default=list(OVERLAP_STRIDES))
    p.add_argument("--step", type=int, default=15, help="frames between candidate starts")
    p.add_argument("--edges", type=float, nargs="+", default=list(OVERLAP_EDGES), help="lower bin edges")
    p.add_argument("--per-bin", type=int, default=10, help="groups per bin and sequence")
    p.add_argument("--max-shared", type=int, default=2, help="frames two selected groups may share")
    p.set_defaults(func=cmd_overlap)

    p = sub.add_parser("isolated", help="groups in which some view overlaps no other view")
    common(p)
    p.add_argument("--sequences", nargs="+", required=True)
    p.add_argument("--size", type=int, default=8)
    p.add_argument("--strides", type=int, nargs="+", default=list(ISOLATED_STRIDES))
    p.add_argument("--step", type=int, default=15, help="frames between candidate starts")
    p.add_argument("--max-best", type=float, default=0.1, help="isolated: best partner's overlap below this")
    p.add_argument("--per-seq", type=int, default=10, help="groups per sequence")
    p.add_argument("--max-shared", type=int, default=2, help="frames two selected groups may share")
    p.set_defaults(func=cmd_isolated)

    p = sub.add_parser("blur", help="synthetic motion blur on base groups")
    common(p)
    bases(p)
    p.add_argument("--lengths", type=float, nargs="+", default=list(BLUR_LENGTHS), help="kernel lengths (px)")
    p.add_argument("--modes", nargs="+", default=list(BLUR_MODES), choices=list(BLUR_MODES))
    p.set_defaults(func=cmd_blur)

    p = sub.add_parser("distractor", help="one inserted distractor view per base group")
    common(p)
    bases(p)
    p.add_argument("--kinds", nargs="+", default=list(DISTRACTOR_KINDS), choices=list(DISTRACTOR_KINDS))
    p.add_argument("--positions", nargs="+", default=list(DISTRACTOR_POSITIONS), choices=list(DISTRACTOR_POSITIONS))
    p.add_argument("--pool", nargs="+", default=list(UNRELATED_POOL), help="sequences for unrelated distractors")
    p.add_argument("--min-gap", type=float, default=3.0, help="hard: seconds from every group view")
    p.add_argument("--max-overlap", type=float, default=0.05, help="hard: max ground-truth overlap with the group")
    p.set_defaults(func=cmd_distractor)

    args = ap.parse_args()
    specs, stats = args.func(args)
    out = Path(args.out)
    write_manifest(specs, out)
    meta = {
        "scenario": args.scenario,
        "args": {k: v for k, v in vars(args).items() if k != "func"},
        "n_groups": len(specs),
        "n_perturbed": sum(bool(s.perturbation) for s in specs),
        "stats": stats,
        "repo": git_state(),
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {len(specs)} groups ({meta['n_perturbed']} perturbed) to {out}")


if __name__ == "__main__":
    main()
