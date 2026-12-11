"""WP2 scenario manifests: overlap bins, motion blur and distractors.

Each function returns :class:`GroupSpec` lists ready for :func:`write_manifest`. All
random choices are drawn here from generators seeded by ``(seed, sequence or base
group)``, and written into the specs, so a manifest does not depend on the order or
number of sequences it was made with.

- **Overlap:** fixed-stride candidate groups at many strides, binned by their worst
  pairwise ground-truth overlap (``overlap_min``), sampled evenly per bin.
- **Isolated:** fixed-stride groups at larger strides in which some view overlaps with
  no other view (``overlap_best_min`` below a threshold).
- **Blur / distractor:** variants of *base groups* (clean groups, e.g. from the WP1
  manifest). Every base also appears unperturbed as a clean control in the same
  manifest. Within a base, only the severity changes: the blurred view and angles stay
  the same across blur lengths, and the distractor frame stays the same across
  positions.
"""

from __future__ import annotations

import zlib
from collections import defaultdict

import numpy as np

from .groups import GroupSpec, SequenceOverlap, overlap_stats
from .tum import TumSequence

OVERLAP_EDGES = (0.0, 0.2, 0.4, 0.7)  # lower bin edges; the last bin is [0.7, 1]
OVERLAP_STRIDES = (1, 2, 3, 5, 8, 12, 20, 30, 45)  # frames between views (30 fps)
ISOLATED_STRIDES = (20, 30, 45, 60, 90, 120, 180)
BLUR_LENGTHS = (5, 15, 30, 50)  # pixels at 640x480
BLUR_MODES = ("one", "all")
DISTRACTOR_KINDS = ("unrelated", "hard")
DISTRACTOR_POSITIONS = ("first", "middle")
# fr3 scenes that look nothing like the evaluation offices (cabinet, wooden zig-zag
# structure with posters, posters on the floor). Small downloads (0.2-0.5 GB).
UNRELATED_POOL = ("fr3_cabinet", "fr3_structure_texture_far", "fr3_nostructure_texture_far")


def make_rng(seed: int, *keys: str) -> np.random.Generator:
    """Generator seeded by ``seed`` and string keys (crc32, stable across processes)."""
    return np.random.default_rng([seed, *(zlib.crc32(k.encode()) for k in keys)])


def bin_label(x: float, edges: tuple[float, ...] = OVERLAP_EDGES) -> str | None:
    """``0.25 -> "0.2-0.4"``, ``0.8 -> "0.7-1"``; None for NaN."""
    if not np.isfinite(x):
        return None
    k = int(np.searchsorted(edges, x, side="right")) - 1
    k = max(k, 0)
    hi = edges[k + 1] if k + 1 < len(edges) else 1
    return f"{edges[k]:g}-{hi:g}"


def _shared(a: set, b: set) -> int:
    return len(a & b)


# --------------------------------------------------------------------------- overlap


def _stride_candidates(seq: TumSequence, overlap: SequenceOverlap, size: int, strides, step: int, progress=None):
    """Every fixed-stride group of ``seq`` with its ground-truth overlap matrix and stats."""
    todo = [(s, start) for s in strides for start in range(0, len(seq) - (size - 1) * s, step)]
    for stride, start in progress(todo) if progress else todo:
        idx = list(range(start, start + (size - 1) * stride + 1, stride))
        M = overlap.matrix(idx)
        yield stride, start, M, overlap_stats(M)


def _select(cands: list, k: int, rng: np.random.Generator, size: int, max_shared: int, frames: list[set]) -> list:
    """Up to ``k`` random candidates ``(stride, start, ...)`` sharing at most ``max_shared`` frames with
    each other and with ``frames`` (updated in place)."""
    out = []
    for c in rng.permutation(len(cands)):
        stride, start = cands[c][0], cands[c][1]
        f = set(range(start, start + (size - 1) * stride + 1, stride))
        if any(_shared(f, g) > max_shared for g in frames):
            continue
        out.append(cands[c])
        frames.append(f)
        if len(out) >= k:
            break
    return out


def overlap_groups(
    seq: TumSequence,
    overlap: SequenceOverlap,
    size: int = 8,
    strides: tuple[int, ...] = OVERLAP_STRIDES,
    step: int = 15,
    edges: tuple[float, ...] = OVERLAP_EDGES,
    per_bin: int = 10,
    max_shared: int = 2,
    seed: int = 0,
    progress=None,
) -> tuple[list[GroupSpec], dict]:
    """Groups of one sequence sampled evenly across overlap bins.

    Candidates are fixed-stride groups for every stride in ``strides``, starting every
    ``step`` frames. Each is binned by ``overlap_min`` (worst view pair). Per bin, up to
    ``per_bin`` candidates are drawn at random, rarest bin first, such that no two
    selected groups share more than ``max_shared`` frames.

    Returns:
        (specs sorted by bin and start, stats with candidate and selected counts per bin)
    """
    rng = make_rng(seed, seq.name, "overlap")
    cands: dict[str, list[tuple[int, int, dict]]] = defaultdict(list)
    for stride, start, _, st in _stride_candidates(seq, overlap, size, strides, step, progress):
        label = bin_label(st["overlap_min"], edges)
        if label is not None:
            cands[label].append((stride, start, st))

    selected: list[tuple[str, int, int, dict]] = []
    frames: list[set] = []
    for label in sorted(cands, key=lambda b: len(cands[b])):
        for stride, start, st in _select(cands[label], per_bin, rng, size, max_shared, frames):
            selected.append((label, stride, start, st))

    specs = []
    for label, stride, start, st in sorted(selected, key=lambda x: (x[0], x[2], x[1])):
        idx = range(start, start + (size - 1) * stride + 1, stride)
        specs.append(
            GroupSpec(
                group_id=f"{seq.name}_overlap_s{stride}_{start:05d}",
                sequence=seq.name,
                timestamps=[seq.frames[i].timestamp for i in idx],
                scenario="overlap",
                seed=seed,
                info={"start": start, "stride": stride, "overlap_bin": label, **st},
            )
        )
    labels = [bin_label(e, edges) for e in edges]
    stats = {
        "candidates": {b: len(cands.get(b, [])) for b in labels},
        "selected": {b: sum(s.info["overlap_bin"] == b for s in specs) for b in labels},
    }
    return specs, stats


def isolated_groups(
    seq: TumSequence,
    overlap: SequenceOverlap,
    size: int = 8,
    strides: tuple[int, ...] = ISOLATED_STRIDES,
    step: int = 15,
    max_best: float = 0.1,
    per_seq: int = 10,
    max_shared: int = 2,
    seed: int = 0,
    progress=None,
) -> tuple[list[GroupSpec], dict]:
    """Fixed-stride groups in which at least one view overlaps with no other view.

    The overlap bins (session 2) never isolate a view: with strides up to 45 frames
    every view keeps a neighbour. Here candidates use larger strides and are kept if
    ``overlap_best_min`` (the worst view's best partner) is below ``max_best``. Such a
    view cannot be registered from the images; a reliable model should flag it.

    ``n_isolated`` counts the views whose best partner is below ``max_best``.
    """
    rng = make_rng(seed, seq.name, "isolated")
    cands = []
    for stride, start, M, st in _stride_candidates(seq, overlap, size, strides, step, progress):
        if np.isfinite(st["overlap_best_min"]) and st["overlap_best_min"] < max_best:
            sym = np.fmin(M, M.T)
            np.fill_diagonal(sym, np.nan)
            n_iso = int(np.sum(np.nanmax(sym, axis=1) < max_best))
            cands.append((stride, start, {**st, "n_isolated": n_iso}))
    chosen = _select(cands, per_seq, rng, size, max_shared, [])
    specs = []
    for stride, start, st in sorted(chosen, key=lambda x: (x[1], x[0])):
        idx = range(start, start + (size - 1) * stride + 1, stride)
        specs.append(
            GroupSpec(
                group_id=f"{seq.name}_isolated_s{stride}_{start:05d}",
                sequence=seq.name,
                timestamps=[seq.frames[i].timestamp for i in idx],
                scenario="isolated",
                seed=seed,
                info={"start": start, "stride": stride, **st},
            )
        )
    return specs, {"candidates": len(cands), "selected": len(specs)}


# --------------------------------------------------------------------------- bases


def select_bases(specs: list[GroupSpec], per_seq: int = 10, max_shared: int = 0, seed: int = 0) -> list[GroupSpec]:
    """Up to ``per_seq`` base groups per sequence, at random, sharing at most ``max_shared`` frames."""
    by_seq: dict[str, list[GroupSpec]] = defaultdict(list)
    for s in specs:
        if not s.perturbation:
            by_seq[s.sequence].append(s)
    out = []
    for name, group in by_seq.items():
        rng = make_rng(seed, name, "bases")
        chosen: list[GroupSpec] = []
        frames: list[set] = []
        for k in rng.permutation(len(group)):
            f = {round(t, 6) for t in group[k].timestamps}
            if any(_shared(f, g) > max_shared for g in frames):
                continue
            chosen.append(group[k])
            frames.append(f)
            if len(chosen) >= per_seq:
                break
        out += sorted(chosen, key=lambda s: s.timestamps[0])
    return out


def _base_info(base: GroupSpec) -> dict:
    keep = {k: v for k, v in base.info.items() if k in ("start", "stride") or k.startswith("overlap")}
    return {"base_group": base.group_id, **keep}


def _variant(base: GroupSpec, suffix: str, scenario: str, perturbation, seed: int, info: dict) -> GroupSpec:
    return GroupSpec(
        group_id=f"{base.group_id}__{suffix}",
        sequence=base.sequence,
        timestamps=list(base.timestamps),
        scenario=scenario,
        perturbation=perturbation,
        seed=seed,
        info={**_base_info(base), **info},
    )


# --------------------------------------------------------------------------- blur


def blur_groups(
    bases: list[GroupSpec],
    lengths: tuple[float, ...] = BLUR_LENGTHS,
    modes: tuple[str, ...] = BLUR_MODES,
    seed: int = 0,
) -> list[GroupSpec]:
    """Clean control + every (mode, length) for each base group.

    ``one`` blurs a single random non-reference view (VGGT anchors the world to view 0;
    the effect of the reference view is studied with the distractor positions).
    ``all`` blurs every view, each at its own random angle.
    """
    specs = []
    for base in bases:
        rng = make_rng(seed, base.group_id, "blur")
        n = len(base.timestamps)
        specs.append(_variant(base, "blur_clean", "blur", None, seed, {"blur_mode": "none", "blur_px": 0.0}))
        for mode in modes:
            if mode == "one":
                views = [int(rng.integers(1, n))]
            elif mode == "all":
                views = list(range(n))
            else:
                raise ValueError(f"unknown blur mode {mode!r}")
            angles = [round(float(a), 2) for a in rng.uniform(0.0, 180.0, size=len(views))]
            for length in lengths:
                p = {"type": "blur", "length_px": float(length), "views": views, "angle_deg": angles}
                info = {"blur_mode": mode, "blur_px": float(length), "blur_n_views": len(views)}
                specs.append(_variant(base, f"blur_{mode}_{length:g}", "blur", p, seed, info))
    return specs


# --------------------------------------------------------------------------- distractor


def find_hard_distractor(
    seq: TumSequence,
    overlap: SequenceOverlap,
    timestamps: list[float],
    rng: np.random.Generator,
    min_gap_s: float = 3.0,
    max_overlap: float = 0.05,
    max_tries: int = 300,
) -> tuple[int, float] | None:
    """A frame of the same sequence that the group's views do not see.

    Candidates are at least ``min_gap_s`` seconds from every group view, tried in
    random order. The first whose ground-truth overlap with every group view (both
    directions) stays below ``max_overlap`` is returned as ``(frame index, overlap)``.
    """
    idx = [seq.index_of(t) for t in timestamps]
    ts = seq.timestamps
    far = np.min(np.abs(ts[:, None] - np.asarray(timestamps)[None]), axis=1) >= min_gap_s
    cands = np.flatnonzero(far)
    for c in rng.permutation(cands)[:max_tries]:
        mo = overlap.max_mutual(int(c), idx, stop_above=max_overlap)
        if mo < max_overlap:
            return int(c), mo
    return None


def distractor_groups(
    bases: list[GroupSpec],
    sequences,
    overlaps,
    kinds: tuple[str, ...] = DISTRACTOR_KINDS,
    positions: tuple[str, ...] = DISTRACTOR_POSITIONS,
    unrelated_pool: tuple[str, ...] = UNRELATED_POOL,
    min_gap_s: float = 3.0,
    max_overlap: float = 0.05,
    seed: int = 0,
) -> tuple[list[GroupSpec], dict]:
    """Clean control + every (kind, position) for each base group.

    - ``unrelated``: a random frame of a random sequence from ``unrelated_pool``.
    - ``hard``: a frame of the same sequence (same room, lighting and camera) that has
      no ground-truth overlap with the group (see :func:`find_hard_distractor`).
      Skipped for bases where no such frame exists (e.g. fr1_xyz always sees one desk).
    - Positions: ``first`` makes the distractor the reference view (index 0);
      ``middle`` inserts it at index ``n // 2``.

    Args:
        sequences: name -> TumSequence (e.g. :class:`SequenceCache`).
        overlaps: name -> SequenceOverlap for the base sequences (hard distractors).

    Returns:
        (specs, stats with the number of bases without a hard distractor per sequence)
    """
    specs = []
    no_hard: dict[str, int] = defaultdict(int)
    for base in bases:
        rng = make_rng(seed, base.group_id, "distractor")
        n = len(base.timestamps)
        specs.append(
            _variant(base, "distr_clean", "distractor", None, seed, {"distractor_kind": "none", "distractor_pos": "none"})
        )
        for kind in kinds:
            if kind == "unrelated":
                pool = [s for s in unrelated_pool if s != base.sequence]
                if not pool:
                    raise ValueError(f"no unrelated sequence for {base.sequence} in pool {unrelated_pool}")
                name = pool[int(rng.integers(len(pool)))]
                seq = sequences[name]
                frame, mo = int(rng.integers(len(seq))), None
            elif kind == "hard":
                seq = sequences[base.sequence]
                found = find_hard_distractor(
                    seq, overlaps[base.sequence], base.timestamps, rng, min_gap_s=min_gap_s, max_overlap=max_overlap
                )
                if found is None:
                    no_hard[base.sequence] += 1
                    continue
                frame, mo = found
            else:
                raise ValueError(f"unknown distractor kind {kind!r}")
            ts = seq.frames[frame].timestamp
            for pos_name in positions:
                pos = {"first": 0, "middle": n // 2}[pos_name]
                p = {"type": "distractor", "kind": kind, "sequence": seq.name, "timestamp": ts, "position": pos}
                info = {
                    "distractor_kind": kind,
                    "distractor_pos": pos_name,
                    "distractor_index": pos,
                    "distractor_sequence": seq.name,
                    "distractor_overlap": mo,
                }
                specs.append(_variant(base, f"distr_{kind}_{pos_name}", "distractor", p, seed, info))
    return specs, {"bases": len(bases), "no_hard_distractor": dict(no_hard)}
