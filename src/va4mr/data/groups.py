"""Multi-view groups: specs, manifests and loading.

A *group* is the set of views passed to the model in one forward pass. Groups are
described by a :class:`GroupSpec` (which frames, which perturbation) and stored as
JSONL manifests, so the exact same groups can be run on the GPU box and analysed on
a laptop.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from ..geometry import covisibility, invert_se3
from .tum import DEFAULT_DATA_ROOT, TumSequence


@dataclass
class GroupSpec:
    group_id: str
    sequence: str  # short name, e.g. "fr1_xyz"
    timestamps: list[float]  # RGB timestamps of the views, in model input order
    scenario: str = "clean"
    perturbation: dict | None = None  # WP2: blur / distractor spec, None = clean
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
    c2w: np.ndarray  # (S, 4, 4) ground-truth camera-to-world
    eval_mask: np.ndarray  # (S,) bool: views that count for the metrics (False = distractor)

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
    """Opens each TUM sequence once."""

    def __init__(self, data_root: str | Path = DEFAULT_DATA_ROOT, **seq_kwargs):
        self.data_root = Path(data_root)
        self.seq_kwargs = seq_kwargs
        self._seqs: dict[str, TumSequence] = {}

    def __getitem__(self, name: str) -> TumSequence:
        if name not in self._seqs:
            self._seqs[name] = TumSequence(name, data_root=self.data_root, **self.seq_kwargs)
        return self._seqs[name]


def group_overlap(group: GroupData, stride: int = 4, rel_tol: float = 0.1) -> dict[str, float]:
    """Ground-truth covisibility of a group (fraction of pixels seen consistently).

    Returns:
        ``overlap_ref_min``: worst view's overlap with the reference view 0 (VGGT's anchor);
        ``overlap_mean``: mean over all ordered view pairs;
        ``overlap_min``: worst view pair.
    """
    w2c = invert_se3(group.c2w)
    n = group.size
    M = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(n):
            if i != j:
                M[i, j] = covisibility(
                    group.depth[i], group.K[i], group.c2w[i], group.depth[j], group.K[j], w2c[j],
                    rel_tol=rel_tol, stride=stride,
                )["consistent"]
    off = ~np.eye(n, dtype=bool)
    return {
        "overlap_ref_min": float(np.nanmin(M[1:, 0])) if n > 1 else float("nan"),
        "overlap_mean": float(np.nanmean(M[off])) if n > 1 else float("nan"),
        "overlap_min": float(np.nanmin(M[off])) if n > 1 else float("nan"),
    }


def load_group(spec: GroupSpec, sequences: SequenceCache) -> GroupData:
    """Load images and ground truth for a group spec."""
    if spec.perturbation:
        raise NotImplementedError("perturbations are added in WP2 (va4mr.data.perturb)")
    seq = sequences[spec.sequence]
    idx = [seq.index_of(t) for t in spec.timestamps]
    images = [seq.load_rgb(i) for i in idx]
    depth = np.stack([seq.load_depth(i) for i in idx])
    K = np.repeat(seq.K[None], len(idx), axis=0)
    c2w = np.stack([seq.frames[i].c2w for i in idx])
    return GroupData(spec, images, depth, K, c2w, eval_mask=np.ones(len(idx), dtype=bool))
