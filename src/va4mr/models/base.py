"""Model-independent prediction format, model interface and a ground-truth oracle.

Every model adapter returns a :class:`Prediction` in one convention, so metrics and
reliability scores never need to know which model produced it.
"""

from __future__ import annotations

import json
import zlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..data.groups import GroupData
from ..geometry import depth_to_world, invert_se3, random_rotation
from ..image_ops import ImageTransform, vggt_crop_transform


@dataclass
class Prediction:
    """Model output for one group, at model resolution (H, W).

    Attributes:
        w2c: (S, 4, 4) world-to-camera poses, OpenCV convention, arbitrary gauge/scale.
        K: (S, 3, 3) intrinsics at model resolution.
        depth: (S, H, W) depth along the optical axis, same (unknown) scale as ``w2c``.
        depth_conf: (S, H, W) confidence of the depth head (higher = more confident).
        points: (S, H, W, 3) world points from a separate point head, if the model has one.
        points_conf: (S, H, W) confidence of the point head.
        transform: how original images were mapped to model resolution.
        model: model name.
        extras: anything else worth keeping (runtime, raw outputs, ...). Must be JSON-serialisable.
    """

    w2c: np.ndarray
    K: np.ndarray
    depth: np.ndarray
    transform: ImageTransform
    model: str
    depth_conf: np.ndarray | None = None
    points: np.ndarray | None = None
    points_conf: np.ndarray | None = None
    extras: dict = field(default_factory=dict)

    @property
    def size(self) -> int:
        return self.w2c.shape[0]

    @property
    def c2w(self) -> np.ndarray:
        return invert_se3(self.w2c)

    def depth_points(self) -> np.ndarray:
        """World points obtained by unprojecting ``depth`` with the predicted cameras."""
        return depth_to_world(self.depth, self.K, self.c2w)

    # -- persistence -------------------------------------------------------------

    _MAPS = ("depth", "depth_conf", "points", "points_conf")

    def save(self, path: str | Path, half: bool = True) -> None:
        """Save as compressed ``.npz``.

        With ``half``, depth and point maps are stored as float16 (relative precision
        ~5e-4). Confidence maps always stay float32: VGGT's ``1 + exp(x)`` can exceed
        the float16 maximum of 65504.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {"w2c": self.w2c.astype(np.float64), "K": self.K.astype(np.float64)}
        for name in self._MAPS:
            a = getattr(self, name)
            if a is not None:
                to_half = half and not name.endswith("_conf")
                arrays[name] = a.astype(np.float16 if to_half else np.float32)
        meta = {"transform": self.transform.to_dict(), "model": self.model, "extras": self.extras}
        arrays["meta"] = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: str | Path) -> "Prediction":
        with np.load(path) as z:
            meta = json.loads(z["meta"].tobytes().decode())
            maps = {name: (z[name].astype(np.float32) if name in z else None) for name in cls._MAPS}
            return cls(
                w2c=z["w2c"],
                K=z["K"],
                transform=ImageTransform.from_dict(meta["transform"]),
                model=meta["model"],
                extras=meta.get("extras", {}),
                **maps,
            )


class GeometryModel(ABC):
    """Interface of all model adapters."""

    name: str = "base"

    @abstractmethod
    def predict(self, group: GroupData) -> Prediction:
        """Run the model on ``group.images`` (real models must not look at ground truth)."""


@dataclass
class OracleNoise:
    """Noise injected by :class:`OracleModel`.

    Attributes:
        rot_deg: every view except the reference is rotated by exactly this angle (random axis).
        trans_rel: every view except the reference is shifted by this fraction of the median
            scene depth (random direction).
        depth_rel: multiplicative Gaussian depth noise (standard deviation, relative).
        gauge_scale: global scale of the predicted world, to check scale invariance.
    """

    rot_deg: float = 0.0
    trans_rel: float = 0.0
    depth_rel: float = 0.0
    gauge_scale: float = 0.37


class OracleModel(GeometryModel):
    """Builds predictions from ground truth + controllable noise.

    The output mimics a real feed-forward model: model resolution (VGGT's 518 crop by
    default), first evaluated camera at the origin, arbitrary global scale, dense depth (holes in
    ground truth are filled with the view's median depth).

    Purpose: check the evaluation code against known answers. With zero noise all
    metrics must report (near) zero error; injected noise must show up as the expected
    error. It is a correctness check, not a replacement for real model runs.
    """

    name = "oracle"

    def __init__(self, noise: OracleNoise | None = None, seed: int = 0, target: int = 518):
        self.noise = noise or OracleNoise()
        self.seed = seed
        self.target = target

    def predict(self, group: GroupData) -> Prediction:
        # crc32, not hash(): str hashes change between Python processes
        rng = np.random.default_rng([self.seed, zlib.crc32(group.spec.group_id.encode())])
        nz = self.noise
        H0, W0 = group.depth.shape[1:]
        tf = vggt_crop_transform(W0, H0, target=self.target)
        K = tf.apply_intrinsics(group.K)
        gt_depth = np.stack([tf.apply_depth(d) for d in group.depth]).astype(np.float64)

        # dense depth with multiplicative noise
        depth = np.empty_like(gt_depth)
        for v in range(group.size):
            d = gt_depth[v]
            valid = d > 0
            fill = np.median(d[valid]) if valid.any() else 1.0
            depth[v] = np.where(valid, d, fill)
        if nz.depth_rel > 0:
            depth *= np.clip(1.0 + nz.depth_rel * rng.normal(size=depth.shape), 0.05, None)
        scene_scale = float(np.median(gt_depth[gt_depth > 0])) if (gt_depth > 0).any() else 1.0

        # A distractor from another scene has no ground-truth pose (NaN): the oracle
        # "predicts" the identity for it. The gauge is fixed by the first evaluated view.
        c2w = np.array(group.c2w, dtype=np.float64, copy=True)
        c2w[~np.isfinite(c2w).all(axis=(1, 2))] = np.eye(4)
        ref = int(np.flatnonzero(group.eval_mask)[0]) if np.any(group.eval_mask) else 0

        # pose noise (reference view untouched)
        for v in range(group.size):
            if v == ref:
                continue
            if nz.rot_deg > 0:
                c2w[v, :3, :3] = c2w[v, :3, :3] @ random_rotation(nz.rot_deg, rng)
            if nz.trans_rel > 0:
                dirn = rng.normal(size=3)
                c2w[v, :3, 3] += nz.trans_rel * scene_scale * dirn / np.linalg.norm(dirn)

        # gauge: express everything in the reference camera's frame, with a global scale
        s = nz.gauge_scale
        to_ref = invert_se3(c2w[ref])
        c2w = to_ref[None] @ c2w
        c2w[:, :3, 3] *= s
        depth *= s
        w2c = invert_se3(c2w)
        points = depth_to_world(depth, K, c2w)

        return Prediction(
            w2c=w2c,
            K=K,
            depth=depth.astype(np.float32),
            depth_conf=np.ones_like(depth, dtype=np.float32),
            points=points.astype(np.float32),
            points_conf=np.ones_like(depth, dtype=np.float32),
            transform=tf,
            model=self.name,
            extras={"noise": vars(nz).copy()},
        )
