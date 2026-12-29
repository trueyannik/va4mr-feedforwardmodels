"""Multi-view groups: specs, manifests and loading.

A *group* is the set of views passed to the model in one forward pass. Groups are
described by a :class:`GroupSpec` (which frames, which perturbation) and stored as
JSONL manifests, so the exact same groups can be run on the GPU box and analysed on
a laptop.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..geometry import covisibility, invert_se3
from .perturb import apply_perturbation, as_list
from .eth3d import Eth3dSequence, is_eth3d
from .tum import DEFAULT_DATA_ROOT, TumSequence


@dataclass
class GroupSpec:
    group_id: str
    sequence: str  # short name, e.g. "fr1_xyz"
    timestamps: list[float]  # RGB timestamps of the true views, in model input order
    scenario: str = "clean"
    # WP2: blur / distractor spec (see va4mr.data.perturb), a list of them, or None = clean.
    # A distractor inserts an extra view, so the model may see more views than timestamps.
    perturbation: dict | list | None = None
    seed: int = 0
    info: dict = field(default_factory=dict)  # free-form (e.g. measured overlap)

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, line: str) -> "GroupSpec":
        return cls(**json.loads(line))


@dataclass
class GroupData:
    """Images and ground truth of one group at the original image resolution."""

    spec: GroupSpec
    images: list[np.ndarray]  # uint8 (H, W, 3) RGB, after any perturbation
    depth: np.ndarray  # (S, H, W) ground-truth depth in metres, 0 = invalid
    K: np.ndarray  # (S, 3, 3)
    c2w: np.ndarray  # (S, 4, 4) ground-truth camera-to-world (NaN for a distractor from another scene)
    eval_mask: np.ndarray  # (S,) bool: views that count for the metrics (False = distractor)
    # per view: sequence, timestamp and perturbation labels (blur_px, is_distractor, ...)
    view_info: list[dict] | None = None

    def __post_init__(self):
        if self.view_info is None:
            self.view_info = [
                {"sequence": self.spec.sequence, "timestamp": float(t), "is_distractor": False, "blur_px": 0.0}
                for t in self.spec.timestamps
            ]
        if len(self.view_info) != len(self.images):
            raise ValueError(f"{len(self.images)} images but {len(self.view_info)} view_info entries")

    @property
    def size(self) -> int:
        return len(self.images)


def write_manifest(specs: list[GroupSpec], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(s.to_json() + "\n" for s in specs))


def read_manifest(path: str | Path) -> list[GroupSpec]:
    return [GroupSpec.from_json(line) for line in Path(path).read_text().splitlines() if line.strip()]


def fixed_stride_groups(
    seq: TumSequence,
    size: int = 8,
    stride: int = 10,
    step: int | None = None,
    max_groups: int | None = None,
    scenario: str = "clean",
) -> list[GroupSpec]:
    """Groups of ``size`` frames spaced ``stride`` frames apart.

    Consecutive groups start ``step`` frames apart (default: ``size * stride``, i.e. no
    shared frames).
    """
    step = step or size * stride
    span = (size - 1) * stride
    specs = []
    for start in range(0, len(seq) - span, step):
        idx = list(range(start, start + span + 1, stride))
        specs.append(
            GroupSpec(
                group_id=f"{seq.name}_{scenario}_s{stride}_{start:05d}",
                sequence=seq.name,
                timestamps=[seq.frames[i].timestamp for i in idx],
                scenario=scenario,
                info={"start": start, "stride": stride},
            )
        )
        if max_groups and len(specs) >= max_groups:
            break
    return specs


class SequenceCache:
    """Opens each TUM or ETH3D sequence once."""

    def __init__(self, data_root: str | Path = DEFAULT_DATA_ROOT, **seq_kwargs):
        self.data_root = Path(data_root)
        self.seq_kwargs = seq_kwargs
        self._seqs: dict[str, TumSequence] = {}

    def __getitem__(self, name: str) -> TumSequence:
        if name not in self._seqs:
            folder = self.data_root / name
            if is_eth3d(folder):
                self._seqs[name] = Eth3dSequence(folder, **self.seq_kwargs)
            else:
                self._seqs[name] = TumSequence(name, data_root=self.data_root, **self.seq_kwargs)
        return self._seqs[name]


def overlap_stats(M: np.ndarray) -> dict[str, float]:
    """Summaries of a pairwise overlap matrix ``M[i, j]`` (fraction of view i seen consistently in j).

    Returns:
        ``overlap_ref_min``: worst view's overlap with the reference view 0 (VGGT's anchor);
        ``overlap_mean``: mean over all ordered view pairs;
        ``overlap_min``: worst view pair (WP2 overlap bins use this);
        ``overlap_best_min``: worst view's best partner, ``min_i max_j min(M_ij, M_ji)``.
        Near zero means some view overlaps with no other view at all.
    """
    n = len(M)
    if n < 2:
        return {k: float("nan") for k in ("overlap_ref_min", "overlap_mean", "overlap_min", "overlap_best_min")}
    off = ~np.eye(n, dtype=bool)
    sym = np.fmin(M, M.T)
    np.fill_diagonal(sym, np.nan)
    return {
        "overlap_ref_min": float(np.nanmin(M[1:, 0])),
        "overlap_mean": float(np.nanmean(M[off])),
        "overlap_min": float(np.nanmin(M[off])),
        "overlap_best_min": float(np.nanmin(np.nanmax(sym, axis=1))),
    }


def overlap_matrix(
    depth: np.ndarray, K: np.ndarray, c2w: np.ndarray, stride: int = 4, rel_tol: float = 0.1
) -> np.ndarray:
    """Ground-truth covisibility ``M[i, j]`` between all views (NaN on the diagonal)."""
    w2c = invert_se3(c2w)
    n = len(depth)
    M = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(n):
            if i != j:
                M[i, j] = covisibility(
                    depth[i], K[i], c2w[i], depth[j], K[j], w2c[j], rel_tol=rel_tol, stride=stride
                )["consistent"]
    return M


def group_overlap(group: GroupData, stride: int = 4, rel_tol: float = 0.1) -> dict[str, float]:
    """Ground-truth covisibility of a group's evaluated views (see :func:`overlap_stats`)."""
    m = np.asarray(group.eval_mask, dtype=bool)
    return overlap_stats(overlap_matrix(group.depth[m], group.K[m], group.c2w[m], stride=stride, rel_tol=rel_tol))


class SequenceOverlap:
    """Memoised ground-truth covisibility between frames of one sequence.

    Used to search many candidate groups (WP2 overlap bins, hard distractors) without
    reloading depth maps or recomputing pairs. Same definition as :func:`group_overlap`.
    """

    def __init__(self, seq: TumSequence, stride: int = 4, rel_tol: float = 0.1, cache_size: int = 512):
        self.seq = seq
        self.stride = stride
        self.rel_tol = rel_tol
        self.c2w = seq.c2w
        self.w2c = invert_se3(self.c2w)
        self.K = seq.K
        self._depth = lru_cache(maxsize=cache_size)(seq.load_depth)
        self._pairs: dict[tuple[int, int], float] = {}

    def __call__(self, i: int, j: int) -> float:
        """Fraction of frame i's valid pixels seen consistently by frame j."""
        key = (i, j)
        if key not in self._pairs:
            self._pairs[key] = covisibility(
                self._depth(i), self.K, self.c2w[i], self._depth(j), self.K, self.w2c[j],
                rel_tol=self.rel_tol, stride=self.stride,
            )["consistent"]
        return self._pairs[key]

    def matrix(self, idx: list[int]) -> np.ndarray:
        n = len(idx)
        M = np.full((n, n), np.nan)
        for a in range(n):
            for b in range(n):
                if a != b:
                    M[a, b] = self(idx[a], idx[b])
        return M

    def max_mutual(self, i: int, idx: list[int], stop_above: float | None = None) -> float:
        """Largest overlap of frame i with any of ``idx``, in either direction.

        With ``stop_above``, returns as soon as one value exceeds it (the result is then
        only a lower bound of the maximum, but enough to reject frame i).
        """
        best = float("nan")
        for j in idx:
            for v in (self(i, j), self(j, i)):
                if np.isfinite(v) and not v <= best:
                    best = v
                if stop_above is not None and best > stop_above:
                    return best
        return best


def load_group(spec: GroupSpec, sequences: SequenceCache) -> GroupData:
    """Load images and ground truth for a group spec, then apply its perturbations in order."""
    seq = sequences[spec.sequence]
    idx = [seq.index_of(t) for t in spec.timestamps]
    images = [seq.load_rgb(i) for i in idx]
    depth = np.stack([seq.load_depth(i) for i in idx])
    K = np.repeat(seq.K[None], len(idx), axis=0)
    c2w = np.stack([seq.frames[i].c2w for i in idx])
    group = GroupData(spec, images, depth, K, c2w, eval_mask=np.ones(len(idx), dtype=bool))
    for p in as_list(spec.perturbation):
        group = apply_perturbation(group, p, sequences)
    return group
