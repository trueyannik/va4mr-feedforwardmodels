"""Illustration of the epipolar check on one image pair of the group in fig_failure_cases.hidden_failure.

Left: image i with a few feature matches. Middle and right: image j with the matched points and the
epipolar lines that follow from the predicted cameras, without and with the unrelated image in first
position. The matches shown are spread over the image and drawn from those that agree with the true
cameras, so that a large distance to the line is an error of the prediction and not a wrong match.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from common import arguments
from fig_failure_cases import CLEAN, STRAY
from style import INK, TEXT_WIDTH, plt, save

from va4mr.data.groups import SequenceCache, load_group, read_manifest
from va4mr.data.tum import DEFAULT_DATA_ROOT
from va4mr.models.base import Prediction
from va4mr.scores.image_scores import fundamental_from_pose, match_features, sampson_distance, sift_features, to_gray

PAIR = (2, 5)  # indices among the eight genuine images
SHOWN = 9
COLOURS = plt.get_cmap("tab10").colors


def spread(points: np.ndarray, n: int) -> list[int]:
    """Farthest-point selection: n well-distributed points."""
    chosen = [int(np.argmin(np.linalg.norm(points - points.mean(axis=0), axis=1)))]
    while len(chosen) < n:
        d = np.min([np.linalg.norm(points - points[c], axis=1) for c in chosen], axis=0)
        chosen.append(int(np.argmax(d)))
    return chosen


def main(args) -> None:
    specs = {s.group_id: s for f in sorted(Path("results/manifests").glob("*.jsonl")) for s in read_manifest(f)}
    seqs = SequenceCache(args.data_root)
    i, j = PAIR
    geometry, group, tf = {}, None, None
    for name in (CLEAN, STRAY):
        pred, group = Prediction.load(args.preds / f"{name}.npz"), load_group(specs[name], seqs)
        real, tf = np.flatnonzero(group.eval_mask), pred.transform
        a, b = real[i], real[j]
        geometry[name] = fundamental_from_pose(pred.K[a], pred.K[b], pred.w2c[b] @ np.linalg.inv(pred.w2c[a]))
        images = [tf.apply_image(group.images[k]) for k in (a, b)]
        K = tf.apply_intrinsics(group.K)
        true = fundamental_from_pose(K[a], K[b], np.linalg.inv(group.c2w[b]) @ group.c2w[a])
    fa, fb = (sift_features(to_gray(im)) for im in images)
    ia, ib = match_features(fa, fb)
    xi, xj = fa.kp[ia], fb.kp[ib]
    correct = np.flatnonzero(sampson_distance(true, xi, xj) < 2)
    shown = correct[spread(xj[correct], SHOWN)]
    share = {name: 100 * np.mean(sampson_distance(F, xi, xj) < 1) for name, F in geometry.items()}
    print(f"{len(xi)} matches, {len(correct)} agree with the true cameras; inliers below 1 px: {share}")

    h, w = images[0].shape[:2]
    gap, top = 0.06, 0.2
    pw = (TEXT_WIDTH - 2 * gap) / 3
    ph = pw * h / w
    fig = plt.figure(figsize=(TEXT_WIDTH, ph + top + 0.02))
    titles = ["Image i with matches", f"(a) Correct prediction: {share[CLEAN]:.0f}% inliers",
              f"(b) Failed prediction: {share[STRAY]:.0f}% inliers"]
    for k, (image, title) in enumerate(zip((images[0], images[1], images[1]), titles)):
        ax = fig.add_axes([k * (pw + gap) / TEXT_WIDTH, 0.01 / (ph + top), pw / TEXT_WIDTH, ph / (ph + top + 0.02)])
        ax.imshow(image, alpha=0.75)
        ax.set(xticks=[], yticks=[], xlim=(0, w - 1), ylim=(h - 1, 0))
        ax.set_title(title, fontsize=8.5, pad=3)
        ax.grid(False)
        for side in ax.spines.values():
            side.set(visible=True, linewidth=0.4, color=INK)
        for m, c in zip(shown, COLOURS):
            p = (xi if k == 0 else xj)[m]
            if k:
                line = geometry[(CLEAN, STRAY)[k - 1]] @ np.r_[xi[m], 1]
                u = np.array([0, w - 1.0]) if abs(line[1]) > abs(line[0]) else None
                if u is None:
                    v = np.array([0, h - 1.0])
                    u = -(line[1] * v + line[2]) / line[0]
                else:
                    v = -(line[0] * u + line[2]) / line[1]
                ax.plot(u, v, color=c, lw=1.1)
            ax.plot(*p, "o", mfc=c, mec="white", mew=0.7, ms=5)
    save(fig, args.out, "epipolar_check")


if __name__ == "__main__":
    args = arguments(
        __doc__,
        data_root=dict(type=Path, default=DEFAULT_DATA_ROOT, help="folder with the TUM sequences"),
        preds=dict(type=Path, default=Path("outputs/preds/float32_fr1_desk"), help="predictions of rerun_float32.py"),
    )
    main(args)
