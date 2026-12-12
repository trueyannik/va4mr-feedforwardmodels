"""Small geometry toolbox shared by data loading, metrics and reliability scores.

Conventions used throughout the package:

- Poses are 4x4 homogeneous matrices. ``c2w`` maps camera to world coordinates,
  ``w2c`` maps world to camera coordinates. Cameras follow the OpenCV convention
  (x right, y down, z forward).
- Pixel ``(u, v)`` = (column, row), with pixel centres at integer coordinates.
- Batched functions accept leading batch dimensions (``...``).
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

# --------------------------------------------------------------------------- SE(3)


def pose_from_tq(t: np.ndarray, q_xyzw: np.ndarray) -> np.ndarray:
    """Build 4x4 pose(s) from translation(s) and quaternion(s) in (x, y, z, w) order."""
    t = np.asarray(t, dtype=np.float64)
    q = np.asarray(q_xyzw, dtype=np.float64)
    batch_shape = t.shape[:-1]
    T = np.tile(np.eye(4), batch_shape + (1, 1))
    T[..., :3, :3] = Rotation.from_quat(q.reshape(-1, 4)).as_matrix().reshape(batch_shape + (3, 3))
    T[..., :3, 3] = t
    return T


def invert_se3(T: np.ndarray) -> np.ndarray:
    """Invert rigid transform(s) of shape (..., 4, 4)."""
    T = np.asarray(T, dtype=np.float64)
    R = T[..., :3, :3]
    t = T[..., :3, 3]
    Rt = np.swapaxes(R, -1, -2)
    out = np.zeros_like(T)
    out[..., :3, :3] = Rt
    out[..., :3, 3] = -np.einsum("...ij,...j->...i", Rt, t)
    out[..., 3, 3] = 1.0
    return out


def to_homogeneous(T34: np.ndarray) -> np.ndarray:
    """Pad (..., 3, 4) extrinsics to (..., 4, 4)."""
    T34 = np.asarray(T34)
    out = np.zeros(T34.shape[:-2] + (4, 4), dtype=np.float64)
    out[..., :3, :] = T34
    out[..., 3, 3] = 1.0
    return out


def rotation_angle_deg(R: np.ndarray) -> np.ndarray:
    """Geodesic angle (degrees) of rotation matrix/matrices (..., 3, 3).

    Uses ``atan2(sin, cos)`` instead of ``arccos``, which loses precision for small angles.
    """
    cos = (np.trace(R, axis1=-2, axis2=-1) - 1.0) / 2.0
    w = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    sin = np.linalg.norm(w, axis=-1) / 2.0
    return np.degrees(np.arctan2(sin, cos))


def angle_between_deg(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Angle (degrees) between vectors along the last axis. NaN if either has zero norm."""
    denom = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    ang = np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), np.sum(a * b, axis=-1)))
    return np.where(denom > eps, ang, np.nan)


def random_rotation(angle_deg: float, rng: np.random.Generator) -> np.ndarray:
    """Rotation by exactly ``angle_deg`` about a uniformly random axis."""
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    return Rotation.from_rotvec(np.radians(angle_deg) * axis).as_matrix()


# --------------------------------------------------------------------------- Sim(3)


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = True) -> tuple[float, np.ndarray, np.ndarray]:
    """Least-squares similarity transform with ``dst ≈ s * R @ src + t``.

    Args:
        src, dst: (N, 3) corresponding points.
        with_scale: estimate the scale ``s`` (otherwise ``s = 1``).

    Returns:
        (s, R, t)
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3:
        raise ValueError(f"expected matching (N, 3) arrays, got {src.shape} and {dst.shape}")
    n = src.shape[0]
    if n < 2:
        raise ValueError("need at least 2 points")
    mu_s = src.mean(0)
    mu_d = dst.mean(0)
    xs = src - mu_s
    xd = dst - mu_d
    cov = xd.T @ xs / n
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    if with_scale:
        var_s = (xs**2).sum() / n
        s = float(np.trace(np.diag(D) @ S) / var_s) if var_s > 0 else 1.0
    else:
        s = 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def apply_sim3(points: np.ndarray, s: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Apply ``x -> s R x + t`` to points (..., 3)."""
    return s * np.einsum("ij,...j->...i", R, points) + t


def sim3_matrix(s: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """4x4 matrix of ``x -> s R x + t``."""
    M = np.eye(4)
    M[:3, :3] = s * R
    M[:3, 3] = t
    return M


# --------------------------------------------------------------------------- cameras


def pixel_grid(height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Pixel coordinate grids ``(u, v)`` of shape (H, W)."""
    v, u = np.meshgrid(np.arange(height, dtype=np.float64), np.arange(width, dtype=np.float64), indexing="ij")
    return u, v


def unproject_depth(depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Back-project depth map(s) (..., H, W) to camera-frame points (..., H, W, 3)."""
    depth = np.asarray(depth, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    H, W = depth.shape[-2:]
    u, v = pixel_grid(H, W)
    fx = K[..., 0, 0][..., None, None]
    fy = K[..., 1, 1][..., None, None]
    cx = K[..., 0, 2][..., None, None]
    cy = K[..., 1, 2][..., None, None]
    x = (u - cx) / fx * depth
    y = (v - cy) / fy * depth
    return np.stack([x, y, depth], axis=-1)


def fit_intrinsics(local_points: np.ndarray, conf: np.ndarray | None = None) -> np.ndarray:
    """Pinhole intrinsics (S, 3, 3) fitted to camera-frame point maps (S, H, W, 3).

    Principal point at the image centre ((W - 1) / 2, (H - 1) / 2: pixel centres at
    integer coordinates, as everywhere in this package). Per view, fx and fy are the
    weighted least-squares solutions of ``u - cx = fx * X / Z`` and ``v - cy = fy * Y / Z``
    (weights: ``conf``, points with Z <= 0 or non-finite values are ignored).
    """
    P = np.asarray(local_points, dtype=np.float64)
    S, H, W = P.shape[:3]
    w_all = np.ones((S, H, W)) if conf is None else np.asarray(conf, dtype=np.float64)
    u, v = pixel_grid(H, W)
    cx, cy = (W - 1) / 2.0, (H - 1) / 2.0
    K = np.tile(np.eye(3), (S, 1, 1))
    for s in range(S):
        X, Y, Z = P[s, ..., 0], P[s, ..., 1], P[s, ..., 2]
        ok = np.isfinite(P[s]).all(-1) & (Z > 1e-9) & np.isfinite(w_all[s]) & (w_all[s] > 0)
        if ok.sum() < 10:
            raise ValueError(f"view {s}: too few valid points to fit intrinsics")
        x, y, w = X[ok] / Z[ok], Y[ok] / Z[ok], w_all[s][ok]
        K[s, 0, 0] = np.sum(w * (u[ok] - cx) * x) / np.sum(w * x * x)
        K[s, 1, 1] = np.sum(w * (v[ok] - cy) * y) / np.sum(w * y * y)
        K[s, 0, 2], K[s, 1, 2] = cx, cy
    return K


def transform_points(T: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply 4x4 transform(s) T (..., 4, 4) to points (..., N1, ..., 3).

    ``T`` is broadcast over all point dimensions between the batch dims and the last axis.
    """
    T = np.asarray(T, dtype=np.float64)
    points = np.asarray(points, dtype=np.float64)
    extra = points.ndim - 1 - (T.ndim - 2)
    R = T[..., :3, :3].reshape(T.shape[:-2] + (1,) * extra + (3, 3))
    t = T[..., :3, 3].reshape(T.shape[:-2] + (1,) * extra + (3,))
    return np.einsum("...ij,...j->...i", R, points) + t


def depth_to_world(depth: np.ndarray, K: np.ndarray, c2w: np.ndarray) -> np.ndarray:
    """Depth map(s) (..., H, W) -> world points (..., H, W, 3)."""
    return transform_points(c2w, unproject_depth(depth, K))


def project_points(points_cam: np.ndarray, K: np.ndarray, eps: float = 1e-9) -> tuple[np.ndarray, np.ndarray]:
    """Project camera-frame points (N, 3) with a single K. Returns (uv (N, 2), z (N,))."""
    z = points_cam[..., 2]
    zs = np.where(np.abs(z) > eps, z, eps)
    u = K[0, 0] * points_cam[..., 0] / zs + K[0, 2]
    v = K[1, 1] * points_cam[..., 1] / zs + K[1, 2]
    return np.stack([u, v], axis=-1), z


def covisibility(
    depth_i: np.ndarray,
    K_i: np.ndarray,
    c2w_i: np.ndarray,
    depth_j: np.ndarray,
    K_j: np.ndarray,
    w2c_j: np.ndarray,
    rel_tol: float = 0.1,
    stride: int = 1,
    min_depth: float = 1e-6,
) -> dict[str, float]:
    """How much of view i is seen consistently by view j.

    Every valid pixel of ``depth_i`` (stride-subsampled) is lifted to 3D, moved into
    camera j and projected. A pixel counts as

    - *in view* if it lands inside image j in front of the camera, and
    - *consistent* if additionally ``|z_proj - depth_j| / depth_j < rel_tol`` at the
      nearest pixel of image j (occlusion / geometry check).

    Pixels that land on a hole of ``depth_j`` (no measurement) cannot be checked and
    are left out of the ``consistent`` fraction instead of counting as inconsistent.
    Otherwise Kinect holes (~25% of pixels) would look like missing overlap.

    Used with ground truth for WP2 overlap bins, and with predictions for the WP3
    multi-view consistency score.

    Returns:
        dict with ``in_view`` (fraction of valid pixels of view i landing in image j),
        ``consistent`` (``in_view`` times the agreement rate among in-view pixels that
        hit a valid depth in image j) and ``n_valid``.
    """
    d = depth_i[::stride, ::stride]
    H, W = depth_i.shape
    vi, ui = np.meshgrid(np.arange(0, H, stride), np.arange(0, W, stride), indexing="ij")
    valid = np.isfinite(d) & (d > min_depth)
    n_valid = int(valid.sum())
    if n_valid == 0:
        return {"in_view": float("nan"), "consistent": float("nan"), "n_valid": 0}
    z = d[valid]
    x = (ui[valid] - K_i[0, 2]) / K_i[0, 0] * z
    y = (vi[valid] - K_i[1, 2]) / K_i[1, 1] * z
    pts_i = np.stack([x, y, z], axis=-1)
    T_ji = np.asarray(w2c_j) @ np.asarray(c2w_i)
    pts_j = transform_points(T_ji, pts_i)
    uv, zj = project_points(pts_j, K_j)
    Hj, Wj = depth_j.shape
    uj = np.round(uv[:, 0]).astype(np.int64)
    vj = np.round(uv[:, 1]).astype(np.int64)
    inside = (zj > min_depth) & (uj >= 0) & (uj < Wj) & (vj >= 0) & (vj < Hj)
    consistent = np.zeros_like(inside)
    unknown = np.zeros_like(inside)
    if inside.any():
        dj = depth_j[vj[inside], uj[inside]]
        ok = np.isfinite(dj) & (dj > min_depth)
        rel = np.abs(zj[inside] - dj) / np.where(ok, dj, 1.0)
        consistent[inside] = ok & (rel < rel_tol)
        unknown[inside] = ~ok
    in_view = float(inside.mean())
    n_checked = int((inside & ~unknown).sum())
    if n_checked:
        frac_ok = consistent.sum() / n_checked  # agreement rate among checkable in-view pixels
        consistent_frac = in_view * float(frac_ok)
    else:
        consistent_frac = 0.0 if in_view == 0.0 else float("nan")
    return {"in_view": in_view, "consistent": consistent_frac, "n_valid": n_valid}
