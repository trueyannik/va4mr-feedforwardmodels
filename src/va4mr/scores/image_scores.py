"""Scores that combine the prediction with the input images (course: L05-L09).

- **Epipolar check (must):** SIFT matches between two views should satisfy the
  epipolar constraint of the *predicted* relative pose and intrinsics. The score is
  the fraction of matches whose Sampson distance is below a pixel threshold. It needs
  no ground truth and no scale: wrong rotation or translation direction breaks it.
  Blind spot: pose errors that move points *along* their epipolar lines (e.g. a
  rotation about the vertical axis for a sideways baseline) barely change it.
- **Classical two-view reference (should):** the relative pose estimated from the same
  matches, compared with the predicted one. Large disagreement flags a pose the images
  do not support. The main estimate is the course's pipeline, implemented here:
  normalised 8-point algorithm (L08, Exercise 06) inside RANSAC with the adaptive
  iteration count (L09, Exercise 07), inliers by epipolar-line distance (L08),
  ``E = K_j^T F K_i``, the pose picked from the four decompositions of E by
  triangulation and the cheirality check (L07-L08, Exercises 05-06), and a nonlinear
  refinement of (R, t) on the inliers (L08 lists it after the normalised 8-point;
  here: robust least squares on the Sampson distance). The 5-point algorithm + RANSAC
  (Nistér, L09; ``cv2.findEssentialMat``) is kept as a comparison (``ref5_*``). On
  fr1_xyz with ground-truth poses the 8-point pipeline has the lower median error
  (1.2° vs 1.4° rotation), the 5-point one the lighter tail (90th percentile 3.5° vs
  7°). The 8-point algorithm is also degenerate when all points lie on one plane.
- **Input-only baselines:** sharpness (variance of the Laplacian) and the number of
  SIFT matches with the other views. They see only the images, not the prediction.

Matching runs at model resolution (images resized with ``pred.transform``), so the
keypoints live in the same pixel frame as the predicted intrinsics.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from ..geometry import angle_between_deg, rotation_angle_deg
from ..models.base import Prediction


@dataclass
class Features:
    kp: np.ndarray  # (N, 2) float64 pixel coordinates (u, v)
    desc: np.ndarray  # (N, 128) float32


def to_gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def sift_features(gray: np.ndarray, n_features: int = 2000) -> Features:
    sift = cv2.SIFT_create(nfeatures=n_features)
    kps, desc = sift.detectAndCompute(gray, None)
    if desc is None or not kps:
        return Features(np.zeros((0, 2)), np.zeros((0, 128), np.float32))
    return Features(np.array([k.pt for k in kps], dtype=np.float64), desc.astype(np.float32))


def match_features(a: Features, b: Features, ratio: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
    """Mutual nearest neighbours that also pass Lowe's ratio test. Returns index arrays into a and b."""
    if len(a.desc) < 2 or len(b.desc) < 2:
        return np.zeros(0, int), np.zeros(0, int)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    ab = bf.knnMatch(a.desc, b.desc, k=2)
    ba = bf.match(b.desc, a.desc)
    back = np.full(len(b.desc), -1)
    for m in ba:
        back[m.queryIdx] = m.trainIdx
    ia, ib = [], []
    for pair in ab:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < ratio * n.distance and back[m.trainIdx] == m.queryIdx:
            ia.append(m.queryIdx)
            ib.append(m.trainIdx)
    return np.asarray(ia, int), np.asarray(ib, int)


def skew(t: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -t[2], t[1]], [t[2], 0.0, -t[0]], [-t[1], t[0], 0.0]])


def fundamental_from_pose(K_i: np.ndarray, K_j: np.ndarray, T_ji: np.ndarray) -> np.ndarray:
    """F with ``x_j^T F x_i = 0`` for the relative pose ``T_ji`` (camera i -> camera j)."""
    R, t = T_ji[:3, :3], T_ji[:3, 3]
    E = skew(t) @ R
    return np.linalg.inv(K_j).T @ E @ np.linalg.inv(K_i)


def sampson_distance(F: np.ndarray, x_i: np.ndarray, x_j: np.ndarray) -> np.ndarray:
    """First-order geometric distance (pixels) of correspondences (N, 2) to the epipolar geometry F."""
    hi = np.column_stack([x_i, np.ones(len(x_i))])
    hj = np.column_stack([x_j, np.ones(len(x_j))])
    Fx = hi @ F.T  # rows: F x_i
    Ftx = hj @ F  # rows: F^T x_j
    num = np.sum(hj * Fx, axis=1) ** 2
    den = Fx[:, 0] ** 2 + Fx[:, 1] ** 2 + Ftx[:, 0] ** 2 + Ftx[:, 1] ** 2
    return np.sqrt(num / np.maximum(den, 1e-300))


def epipolar_line_distance(F: np.ndarray, x_i: np.ndarray, x_j: np.ndarray) -> np.ndarray:
    """Epipolar-line distance (L08) of correspondences (N, 2) in pixels.

    Root mean square of the two point-to-line distances, ``d(x_j, F x_i)`` and
    ``d(x_i, F^T x_j)``. ``F`` may be a batch (B, 3, 3); the result is then (B, N).
    """
    hi = np.column_stack([x_i, np.ones(len(x_i))])
    hj = np.column_stack([x_j, np.ones(len(x_j))])
    l_j = np.einsum("...ab,nb->...na", F, hi)  # epipolar lines in image j
    l_i = np.einsum("...ba,nb->...na", F, hj)  # epipolar lines in image i
    alg = np.abs(np.sum(hj * l_j, axis=-1))  # algebraic error |x_j^T F x_i|
    d_j = alg / np.maximum(np.hypot(l_j[..., 0], l_j[..., 1]), 1e-300)
    d_i = alg / np.maximum(np.hypot(l_i[..., 0], l_i[..., 1]), 1e-300)
    return np.sqrt(0.5 * (d_i**2 + d_j**2))


def hartley_normalisation(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Homogeneous points with centroid 0 and RMS distance sqrt(2) (L08), and the 3x3 transform.

    ``x`` is (..., N, 2); batches of point sets are normalised independently.
    """
    mu = x.mean(axis=-2, keepdims=True)
    sigma = np.sqrt(np.mean(np.sum((x - mu) ** 2, axis=-1), axis=-1))[..., None, None]
    s = np.sqrt(2.0) / np.maximum(sigma, 1e-12)
    h = np.concatenate([(x - mu) * s, np.ones(x.shape[:-1] + (1,))], axis=-1)
    T = np.zeros(x.shape[:-2] + (3, 3))
    T[..., 0, 0] = T[..., 1, 1] = s[..., 0, 0]
    T[..., 0, 2] = -s[..., 0, 0] * mu[..., 0, 0]
    T[..., 1, 2] = -s[..., 0, 0] * mu[..., 0, 1]
    T[..., 2, 2] = 1.0
    return h, T


def fundamental_eight_point(x_i: np.ndarray, x_j: np.ndarray) -> np.ndarray:
    """Normalised 8-point algorithm (L08, Exercise 06): F with ``x_j^T F x_i = 0``, rank 2.

    ``x_i``, ``x_j`` are (..., N, 2) pixel coordinates with N >= 8; batches give (..., 3, 3).
    """
    h_i, T_i = hartley_normalisation(x_i)
    h_j, T_j = hartley_normalisation(x_j)
    A = (h_j[..., :, :, None] * h_i[..., :, None, :]).reshape(h_i.shape[:-1] + (9,))
    _, _, Vt = np.linalg.svd(A)  # least-squares solution of A vec(F) = 0
    F = Vt[..., -1, :].reshape(h_i.shape[:-2] + (3, 3))
    U, sv, Vt = np.linalg.svd(F)  # closest rank-2 matrix
    sv[..., 2] = 0.0
    F = U @ (sv[..., :, None] * Vt)
    return np.swapaxes(T_j, -1, -2) @ F @ T_i  # undo the normalisation


def ransac_fundamental(
    x_i: np.ndarray,
    x_j: np.ndarray,
    thr_px: float = 1.0,
    p: float = 0.99,
    max_iters: int = 5000,
    batch: int = 256,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray] | None:
    """8-point RANSAC (L09): F and the inlier mask, or None.

    Samples of 8 matches are drawn ``batch`` at a time; after each batch the needed
    number of iterations is updated from the best inlier fraction w as
    ``k = log(1 - p) / log(1 - w^8)`` (capped at ``max_iters``). F is re-estimated from
    all inliers of the best sample at the end.
    """
    N = len(x_i)
    if N < 8:
        return None
    rng = np.random.default_rng(seed)
    best_n, best_inl = 0, None
    k_needed, done = max_iters, 0
    while done < min(k_needed, max_iters):
        b = min(batch, max_iters - done)
        idx = np.argpartition(rng.random((b, N)), 8, axis=1)[:, :8]
        with np.errstate(invalid="ignore", divide="ignore"):
            F = fundamental_eight_point(x_i[idx], x_j[idx])
            inl = epipolar_line_distance(F, x_i, x_j) < thr_px
        n = inl.sum(axis=1)
        m = int(np.argmax(n))
        if n[m] > best_n:
            best_n, best_inl = int(n[m]), inl[m]
            w = best_n / N
            k_needed = 0 if w >= 1.0 else int(np.ceil(np.log(1 - p) / np.log1p(-(w**8))))
        done += b
    if best_n < 8:
        return None
    F = fundamental_eight_point(x_i[best_inl], x_j[best_inl])
    inl = epipolar_line_distance(F, x_i, x_j) < thr_px
    if inl.sum() < 8:
        return None
    return F, inl


def decompose_essential(E: np.ndarray) -> tuple[tuple[np.ndarray, np.ndarray], np.ndarray]:
    """The two rotations and the translation direction u3 (up to sign) of E (L08, Exercise 06)."""
    U, _, Vt = np.linalg.svd(E)
    W = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    Rs = []
    for R in (U @ W @ Vt, U @ W.T @ Vt):
        Rs.append(-R if np.linalg.det(R) < 0 else R)
    return (Rs[0], Rs[1]), U[:, 2]


def triangulate_linear(n_i: np.ndarray, n_j: np.ndarray, P_i: np.ndarray, P_j: np.ndarray) -> np.ndarray:
    """Linear (DLT) triangulation (L07, Exercise 05) of normalised points (N, 2) -> (N, 3)."""
    A = np.stack(
        [
            n_i[:, :1] * P_i[2] - P_i[0],
            n_i[:, 1:] * P_i[2] - P_i[1],
            n_j[:, :1] * P_j[2] - P_j[0],
            n_j[:, 1:] * P_j[2] - P_j[1],
        ],
        axis=1,
    )
    _, _, Vt = np.linalg.svd(A)
    X = Vt[:, -1, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        return X[:, :3] / X[:, 3:]


def disambiguate_pose(
    Rs: tuple[np.ndarray, np.ndarray], u3: np.ndarray, n_i: np.ndarray, n_j: np.ndarray
) -> tuple[np.ndarray, np.ndarray, int]:
    """Pick (R, t) of the four candidates with most points in front of both cameras (cheirality)."""
    P_i = np.hstack([np.eye(3), np.zeros((3, 1))])
    best = (Rs[0], u3, -1)
    for R in Rs:
        for t in (u3, -u3):
            X = triangulate_linear(n_i, n_j, P_i, np.column_stack([R, t]))
            n_front = int(np.sum((X[:, 2] > 0) & ((X @ R[2] + t[2]) > 0)))
            if n_front > best[2]:
                best = (R, t, n_front)
    return best


def refine_pose(
    R: np.ndarray, t: np.ndarray, x_i: np.ndarray, x_j: np.ndarray, K_i: np.ndarray, K_j: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Nonlinear refinement of (R, unit t) on inlier matches: robust least squares on the Sampson distance.

    Five parameters: a rotation vector and the two angles of the translation direction.
    """

    def unpack(q):
        th, ph = q[3], q[4]
        return Rotation.from_rotvec(q[:3]).as_matrix(), np.array(
            [np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)]
        )

    def residuals(q):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = unpack(q)
        return sampson_distance(fundamental_from_pose(K_i, K_j, T), x_i, x_j)

    t = t / np.linalg.norm(t)
    q0 = np.r_[Rotation.from_matrix(R).as_rotvec(), np.arccos(np.clip(t[2], -1.0, 1.0)), np.arctan2(t[1], t[0])]
    return unpack(least_squares(residuals, q0, loss="huber", f_scale=1.0).x)


def _normalise_with_K(x: np.ndarray, K: np.ndarray) -> np.ndarray:
    return (np.column_stack([x, np.ones(len(x))]) @ np.linalg.inv(K).T)[:, :2]


def two_view_pose(
    x_i: np.ndarray,
    x_j: np.ndarray,
    K_i: np.ndarray,
    K_j: np.ndarray,
    thr_px: float = 1.0,
    seed: int = 0,
    method: str = "8pt",
    refine: bool = True,
) -> tuple[np.ndarray, np.ndarray, int] | None:
    """Relative pose (R, unit t, number of inliers) of camera j w.r.t. camera i from matches.

    ``method="8pt"``: normalised 8-point RANSAC on pixels, ``E = K_j^T F K_i``,
    decomposition and cheirality check (the course pipeline), then :func:`refine_pose`
    on the inliers if ``refine``. ``method="5pt"``: OpenCV's 5-point RANSAC on
    normalised points. The two views may have different K. Returns None if the
    estimate fails.
    """
    if method == "8pt":
        est = ransac_fundamental(x_i, x_j, thr_px=thr_px, seed=seed)
        if est is None:
            return None
        F, inl = est
        Rs, u3 = decompose_essential(K_j.T @ F @ K_i)
        R, t, n_front = disambiguate_pose(Rs, u3, _normalise_with_K(x_i[inl], K_i), _normalise_with_K(x_j[inl], K_j))
        if n_front < 8:
            return None
        if refine:
            R, t = refine_pose(R, t, x_i[inl], x_j[inl], K_i, K_j)
        return R, t / np.linalg.norm(t), int(inl.sum())
    if method != "5pt":
        raise ValueError(f"unknown method {method!r}")
    if len(x_i) < 8:
        return None
    n_i = cv2.undistortPoints(x_i.reshape(-1, 1, 2), K_i, None).reshape(-1, 2)
    n_j = cv2.undistortPoints(x_j.reshape(-1, 1, 2), K_j, None).reshape(-1, 2)
    f = 0.25 * (K_i[0, 0] + K_i[1, 1] + K_j[0, 0] + K_j[1, 1])
    cv2.setRNGSeed(seed)
    E, mask = cv2.findEssentialMat(n_i, n_j, np.eye(3), method=cv2.RANSAC, prob=0.999, threshold=thr_px / f)
    if E is None or E.shape != (3, 3):
        return None
    n_in, R, t, _ = cv2.recoverPose(E, n_i, n_j, np.eye(3), mask=mask)
    if n_in < 5:
        return None
    return R, t.ravel(), int(n_in)


def laplacian_sharpness(img: np.ndarray) -> float:
    """log10 of the variance of the Laplacian (higher = sharper)."""
    return float(np.log10(cv2.Laplacian(to_gray(img), cv2.CV_64F).var() + 1e-12))


def image_scores(
    pred: Prediction,
    images: list[np.ndarray],
    thr_px: float = 3.0,
    extra_thr_px: tuple[float, ...] = (1.0, 10.0),
    min_matches: int = 15,
    n_features: int = 2000,
    ratio: float = 0.8,
    two_view: bool = True,
) -> tuple[dict, dict]:
    """Epipolar check, two-view reference and input-only baselines for one group.

    Per pair (i < j) with at least ``min_matches`` matches: inlier ratio (Sampson
    distance < ``thr_px`` at model resolution), and the angles between the predicted
    relative rotation and translation direction and those of the 8-point reference
    (``ref_*``) and the 5-point reference (``ref5_*``).

    The epipolar check uses the Sampson distance, a first-order approximation of the
    reprojection error (the most accurate of L08's error measures, which needs a
    triangulation). It is close to the epipolar-line distance used inside RANSAC.

    Threshold: with ground-truth poses on fr1_xyz (raw images, 518 px wide), the
    median Sampson distance of SIFT matches is 0.9 px; 78% are below 2 px, 84% below
    3 px (the rest are wrong matches). 1° of rotation error already moves points by
    ~7 px, so the ratio saturates for large errors. ``extra_thr_px`` adds group-level
    ratios at other thresholds (``epi_inlier_1px``, ...) for the threshold ablation, and
    ``epi_sampson`` (median distance) has no threshold at all.

    Per view (over the view's evaluable pairs):
        ``epi_inlier`` (match-weighted inlier ratio), ``ref_rot_err``, ``ref_trans_err``,
        ``ref5_rot_err``, ``ref5_trans_err`` (medians), ``in_matches`` (most matches with
        any other view), ``in_sharpness``.
    Group: the same over all pairs, plus the worst view (``*_view_min`` / ``*_view_max``).
    """
    S = pred.size
    if len(images) != S:
        raise ValueError(f"{len(images)} images for a {S}-view prediction")
    tf = pred.transform
    feats = [sift_features(to_gray(tf.apply_image(img)), n_features) for img in images]
    w2c, c2w = pred.w2c, pred.c2w

    n_match = np.zeros((S, S))
    inl = np.full((S, S), np.nan)
    inl_extra = {t: np.full((S, S), np.nan) for t in extra_thr_px}
    samp = np.full((S, S), np.nan)
    rot = {m: np.full((S, S), np.nan) for m in ("8pt", "5pt")}
    trans = {m: np.full((S, S), np.nan) for m in ("8pt", "5pt")}
    for i in range(S):
        for j in range(i + 1, S):
            ia, ib = match_features(feats[i], feats[j], ratio=ratio)
            n_match[i, j] = n_match[j, i] = len(ia)
            if len(ia) < min_matches:
                continue
            x_i, x_j = feats[i].kp[ia], feats[j].kp[ib]
            T_ji = w2c[j] @ c2w[i]
            d = sampson_distance(fundamental_from_pose(pred.K[i], pred.K[j], T_ji), x_i, x_j)
            inl[i, j] = inl[j, i] = float(np.mean(d < thr_px))
            for t, M in inl_extra.items():
                M[i, j] = M[j, i] = float(np.mean(d < t))
            samp[i, j] = samp[j, i] = float(np.median(d))
            if two_view:
                for m in ("8pt", "5pt"):
                    est = two_view_pose(x_i, x_j, pred.K[i], pred.K[j], method=m)
                    if est is not None:
                        R, t, _ = est
                        rot[m][i, j] = rot[m][j, i] = float(rotation_angle_deg(R.T @ T_ji[:3, :3]))
                        trans[m][i, j] = trans[m][j, i] = float(angle_between_deg(t, T_ji[:3, 3]))

    ok = np.isfinite(inl)
    w = np.where(ok, n_match, 0.0)
    wi = np.where(ok, inl, 0.0)

    def nanmed_rows(M):
        return np.array([np.nanmedian(r) if np.isfinite(r).any() else np.nan for r in M])

    v = {
        "epi_inlier": np.where(w.sum(1) > 0, (w * wi).sum(1) / np.maximum(w.sum(1), 1e-12), np.nan),
        "epi_sampson": nanmed_rows(samp),
        "ref_rot_err": nanmed_rows(rot["8pt"]),
        "ref_trans_err": nanmed_rows(trans["8pt"]),
        "ref5_rot_err": nanmed_rows(rot["5pt"]),
        "ref5_trans_err": nanmed_rows(trans["5pt"]),
        "in_matches": n_match.max(axis=1),
        "in_sharpness": np.array([laplacian_sharpness(img) for img in images]),
    }
    upper = np.triu(np.ones((S, S), bool), 1)

    def nanmed(M):
        return float(np.nanmedian(M[upper])) if np.isfinite(M[upper]).any() else np.nan

    g = {
        "epi_inlier": float((w * wi)[upper].sum() / w[upper].sum()) if w[upper].sum() > 0 else np.nan,
        "epi_inlier_view_min": float(np.nanmin(v["epi_inlier"])) if np.isfinite(v["epi_inlier"]).any() else np.nan,
        **{
            f"epi_inlier_{t:g}px": float((w * np.where(ok, M, 0.0))[upper].sum() / w[upper].sum())
            if w[upper].sum() > 0 else np.nan
            for t, M in inl_extra.items()
        },
        "epi_pairs_frac": float(ok[upper].mean()),
        "epi_sampson": float(np.nanmedian(samp[upper])) if ok[upper].any() else np.nan,
        "ref_rot_err": nanmed(rot["8pt"]),
        "ref_trans_err": nanmed(trans["8pt"]),
        "ref_rot_err_view_max": float(np.nanmax(v["ref_rot_err"])) if np.isfinite(v["ref_rot_err"]).any() else np.nan,
        "ref5_rot_err": nanmed(rot["5pt"]),
        "ref5_trans_err": nanmed(trans["5pt"]),
        "in_matches_min": float(v["in_matches"].min()),
        "in_matches_mean": float(n_match[upper].mean()),
        "in_sharpness_min": float(v["in_sharpness"].min()),
    }
    return g, v
