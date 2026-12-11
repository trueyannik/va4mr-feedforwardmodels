"""WP2 perturbations: synthetic motion blur and distractor views.

A perturbation is a JSON-serialisable dict stored in ``GroupSpec.perturbation`` (one
dict, or a list of dicts applied in order). Every random choice (view, angle,
distractor frame) is drawn when the manifest is made and written into the dict, so
loading a group is deterministic and needs no seed.

Blur::

    {"type": "blur", "length_px": 15, "views": [3], "angle_deg": [41.7]}

    Linear motion blur of ``length_px`` pixels at the original 640x480 resolution,
    one angle per blurred view (degrees, from the +x axis towards +y, i.e. clockwise
    on screen). ``views`` index the group as it is when the blur is applied.

Distractor::

    {"type": "distractor", "kind": "unrelated", "sequence": "fr3_cabinet",
     "timestamp": 1341841278.84, "position": 0}

    Inserts the RGB frame ``timestamp`` of ``sequence`` before index ``position``, so
    the group grows by one view. The inserted view is excluded from the metrics
    (``eval_mask`` False). Its ground-truth pose is kept only if it comes from the
    group's own sequence (same world frame); otherwise it is NaN.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from .groups import GroupData, SequenceCache


def as_list(perturbation: dict | list | None) -> list[dict]:
    if not perturbation:
        return []
    return [perturbation] if isinstance(perturbation, dict) else list(perturbation)


# --------------------------------------------------------------------------- blur


def motion_blur_kernel(length: float, angle_deg: float) -> np.ndarray:
    """Normalised linear motion-blur kernel: a line of ``length`` pixels through the centre.

    The line is sampled densely and splatted with bilinear weights, so non-integer
    lengths and arbitrary angles give smooth kernels. ``length <= 1`` returns the
    identity kernel.
    """
    if length <= 1:
        return np.ones((1, 1), dtype=np.float32)
    size = int(math.ceil(length)) + 2
    size += 1 - size % 2  # odd, so the centre is a pixel
    c = size // 2
    k = np.zeros((size, size), dtype=np.float64)
    a = math.radians(angle_deg)
    d = np.array([math.cos(a), math.sin(a)])
    for t in np.linspace(-length / 2, length / 2, int(math.ceil(length * 4)) + 1):
        x, y = c + t * d[0], c + t * d[1]
        x0, y0 = int(math.floor(x)), int(math.floor(y))
        fx, fy = x - x0, y - y0
        k[y0, x0] += (1 - fx) * (1 - fy)
        k[y0, x0 + 1] += fx * (1 - fy)
        k[y0 + 1, x0] += (1 - fx) * fy
        k[y0 + 1, x0 + 1] += fx * fy
    return (k / k.sum()).astype(np.float32)


def motion_blur(img: np.ndarray, length: float, angle_deg: float) -> np.ndarray:
    """Blur a uint8 RGB image (in sRGB space, like ImageNet-C). Borders are reflected."""
    if length <= 1:
        return img.copy()
    k = motion_blur_kernel(length, angle_deg)
    out = cv2.filter2D(img.astype(np.float32), -1, k, borderType=cv2.BORDER_REFLECT_101)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _apply_blur(group: GroupData, p: dict) -> GroupData:
    views = list(p["views"])
    angles = list(p["angle_deg"])
    if len(angles) != len(views):
        raise ValueError(f"blur: {len(views)} views but {len(angles)} angles")
    images = list(group.images)
    info = [dict(v) for v in group.view_info]
    for v, a in zip(views, angles):
        images[v] = motion_blur(images[v], float(p["length_px"]), float(a))
        info[v].update(blur_px=float(p["length_px"]), blur_angle_deg=float(a))
    return replace(group, images=images, view_info=info)


# --------------------------------------------------------------------------- distractor


def _apply_distractor(group: GroupData, p: dict, sequences: SequenceCache) -> GroupData:
    seq = sequences[p["sequence"]]
    i = seq.index_of(p["timestamp"])
    pos = int(p["position"])
    if not 0 <= pos <= group.size:
        raise ValueError(f"distractor position {pos} outside 0..{group.size}")
    img = seq.load_rgb(i)
    if img.shape != group.images[0].shape:
        raise ValueError(f"distractor image {img.shape} does not match group images {group.images[0].shape}")
    same_world = seq.name == group.spec.sequence
    c2w = seq.frames[i].c2w if same_world else np.full((4, 4), np.nan)

    images = list(group.images)
    images.insert(pos, img)
    info = [dict(v) for v in group.view_info]
    info.insert(
        pos,
        {
            "sequence": seq.name,
            "timestamp": float(p["timestamp"]),
            "is_distractor": True,
            "distractor_kind": p.get("kind", ""),
            "blur_px": 0.0,
        },
    )
    return replace(
        group,
        images=images,
        depth=np.insert(group.depth, pos, seq.load_depth(i), axis=0),
        K=np.insert(group.K, pos, seq.K, axis=0),
        c2w=np.insert(group.c2w, pos, c2w, axis=0),
        eval_mask=np.insert(group.eval_mask, pos, False),
        view_info=info,
    )


def apply_perturbation(group: GroupData, p: dict, sequences: SequenceCache) -> GroupData:
    kind = p.get("type")
    if kind == "blur":
        return _apply_blur(group, p)
    if kind == "distractor":
        return _apply_distractor(group, p, sequences)
    raise ValueError(f"unknown perturbation type {kind!r}")
