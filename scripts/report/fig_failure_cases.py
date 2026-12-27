"""Failure-case figures and cover image, from the VGGT predictions stored by ``scripts/rerun_float32.py``.

    hidden_failure   the same eight images with and without an unrelated image in first position
    other_failures   a blur failure and a borderline failure that the scores miss
    cover            input images and camera paths of the first example, 16:9

Each row shows one image of the group, its true depth, the predicted depth, the confidence of
the depth head and the cameras of the whole group.

- Depth: the prediction is scaled by one factor per group (median of true / predicted depth),
  like the group AbsRel in the tables. White = no Kinect measurement.
- Cameras: a prediction has no fixed position, orientation or scale. It is rotated so that the camera
  orientations agree best with the true ones, its first camera of the scene is put on the true one, and
  the scale is fitted to the positions. An alignment of the positions alone (Umeyama) would turn the
  viewing directions of a wrong path by up to 50 degrees, although VGGT predicts them almost correctly.
  The error measures compare pairs of images and need no alignment. The cameras are drawn in the plane in
  which the true camera moves most: the marker is the position, the triangle opens in the viewing direction
  with the horizontal field of view of the camera.

Needs the TUM sequence fr1_desk, fr3_nostructure_texture_far and the stored predictions.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from common import arguments
from matplotlib.colors import LogNorm, to_rgb
from matplotlib.lines import Line2D
from style import DISTRACTOR, INK, PREDICTED, SHADE, TEXT_WIDTH, plt, save

from va4mr.data.groups import SequenceCache, load_group, read_manifest
from va4mr.data.tum import DEFAULT_DATA_ROOT
from va4mr.evaluation import evaluate_group
from va4mr.geometry import apply_sim3
from va4mr.models.base import Prediction
from va4mr.scores import compute_scores

STRAY, CLEAN = "fr1_desk_clean_s10_00400__distr_unrelated_first", "fr1_desk_clean_s10_00400__distr_clean"
BLUR, MISSED = "fr1_desk_clean_s10_00200__blur_all_50", "fr1_desk_overlap_s5_00210"
COLUMNS = ["Image", "True depth", "Predicted depth", "Model confidence", "Camera positions"]
W, GAP = 1.13, 0.05  # width of an image panel and gap between panels, in inches
H = W * 392 / 518
CAMERAS_W = 1.24  # width of the camera panel, in inches


def align(est: np.ndarray, gt: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Scale, rotation and shift for the drawings: orientations first, then the first camera, then the scale."""
    U, _, Vt = np.linalg.svd(np.einsum("nij,nkj->ik", gt[:, :3, :3], est[:, :3, :3]))
    R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt  # mean rotation from the predicted to the true orientations
    x, y = (est[:, :3, 3] - est[0, :3, 3]) @ R.T, gt[:, :3, 3] - gt[0, :3, 3]
    s = (y * x).sum() / (x**2).sum()  # least squares, with the first camera fixed
    return s, R, gt[0, :3, 3] - s * R @ est[0, :3, 3]


class Case:
    """One group: images, truth, prediction and errors, without the inserted image."""

    def __init__(self, name: str, specs: dict, seqs, preds: Path):
        self.pred, self.group = Prediction.load(preds / f"{name}.npz"), load_group(specs[name], seqs)
        self.errors, _ = evaluate_group(self.pred, self.group)
        self.scores, _ = compute_scores(self.pred, self.group.images)
        self.real = np.flatnonzero(self.group.eval_mask)  # indices of the genuine images
        tf = self.pred.transform
        self.gt_depth = np.stack([tf.apply_depth(d) for d in self.group.depth[self.real]])
        self.depth = self.pred.depth[self.real]
        ok = self.gt_depth > 0
        self.depth = self.depth * np.median(self.gt_depth[ok] / self.depth[ok])
        self.conf = self.pred.depth_conf[self.real]
        self.inputs = [tf.apply_image(im) for im in self.group.images]
        self.images = [self.inputs[i] for i in self.real]
        self.K = tf.apply_intrinsics(self.group.K)[self.real]

    def cameras(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """True and aligned predicted positions (N, 3) and viewing directions (N, 3)."""
        gt, est = self.group.c2w[self.real], np.linalg.inv(self.pred.w2c[self.real])
        s, R, t = align(est, gt)
        return gt[:, :3, 3], apply_sim3(est[:, :3, 3], s, R, t), gt[:, :3, 2], est[:, :3, 2] @ R.T

    def summary(self) -> str:
        e = self.errors
        return (f"AUC@30 {e['auc30']:.2f},  AbsRel {100 * e['abs_rel_group']:.1f}%,  "
                f"epipolar inliers {100 * self.scores['epi_inlier_1px']:.0f}%")


def camera_plane(cases: list[Case]) -> tuple[np.ndarray, np.ndarray, float]:
    """Plane of largest true motion of the first case, and a half width that shows every camera."""
    gt = cases[0].cameras()[0]
    origin = gt.mean(axis=0)
    basis = np.linalg.svd(gt - origin)[2][:2]
    reach = max(np.abs((p - origin) @ basis.T).max() for c in cases for p in c.cameras()[:2])
    return basis, origin, reach * 1.35


def triangles(case: Case, plane: tuple, length: float = 0.15) -> list[np.ndarray]:
    """True and predicted cameras in the plane, in cm: (N, 3, 2) with the position first, then the two far corners."""
    basis, origin, half = plane
    gt, est, gt_dir, est_dir = case.cameras()
    spread = case.inputs[0].shape[1] / 2 / case.K[:, 0, 0]  # tangent of half the horizontal field of view
    result = []
    for pos, direction in ((gt, gt_dir), (est, est_dir)):
        p, d = (pos - origin) @ basis.T * 100, direction @ basis.T * half * length * 100
        side = np.column_stack([-d[:, 1], d[:, 0]]) * spread[:, None]
        result.append(np.stack([p, p + d + side, p + d - side], axis=1))
    return result


def limits(cases: list[Case], plane: tuple, ratio: float, margin: float = 1.08, top: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Axis limits with width / height = ``ratio`` that show every camera. ``top``: share of free space above."""
    corners = np.concatenate([t.reshape(-1, 2) for c in cases for t in triangles(c, plane)])
    low, high = corners.min(axis=0), corners.max(axis=0)
    high[1] += top * (high[1] - low[1])
    centre, reach = (low + high) / 2, margin * max((high - low) / [2 * ratio, 2])
    return centre[0] + ratio * reach * np.array([-1, 1]), centre[1] + reach * np.array([-1, 1])


def draw_cameras(ax, case: Case, plane: tuple, size: float = 2.8, lw: float = 0.8) -> None:
    for corners, colour, marker, z in zip(triangles(case, plane), (INK, PREDICTED), "os", (3, 4)):
        ax.plot(*corners[:, 0].T, color=colour, lw=lw, alpha=0.6, zorder=2)
        for c in corners:
            ax.fill(*c.T, facecolor=(*to_rgb(colour), SHADE), edgecolor=colour, lw=lw, joinstyle="round", zorder=z)
        ax.plot(*corners[:, 0].T, marker, color=colour, ms=size, lw=0, zorder=z + 2)
    ax.set_aspect("equal")
    ax.grid(False)


def camera_handles(size: float = 3) -> list[Line2D]:
    return [Line2D([], [], color=INK, marker="o", ms=size, lw=0.8, label="true cameras"),
            Line2D([], [], color=PREDICTED, marker="s", ms=size, lw=0.8, label="predicted cameras")]


def picture(ax, image, frame: str | None = None, lw: float = 1.6, **kwargs):
    ax.set(xticks=[], yticks=[])
    ax.grid(False)
    for side in ax.spines.values():
        side.set(visible=True, color=frame or INK, linewidth=lw if frame else 0.4)
    return ax.imshow(image, **kwargs)


def panel_axes(fig, height: float, top: float) -> list:
    y = 1 - (top + H) / height
    axes = [fig.add_axes([(k * (W + GAP) + 0.01) / TEXT_WIDTH, y, W / TEXT_WIDTH, H / height]) for k in range(4)]
    return axes + [fig.add_axes([1 - (CAMERAS_W + 0.01) / TEXT_WIDTH, y, CAMERAS_W / TEXT_WIDTH, H / height])]


def draw_row(fig, height: float, top: float, case: Case, view: int, title: str, together: list[Case], header: bool) -> None:
    axes = panel_axes(fig, height, top)
    gt = np.where(case.gt_depth[view] > 0, case.gt_depth[view], np.nan)
    lo, hi = np.nanpercentile(gt, [2, 98])
    picture(axes[0], case.images[view])
    picture(axes[1], gt, cmap="viridis", vmin=lo, vmax=hi)
    depth = picture(axes[2], case.depth[view], cmap="viridis", vmin=lo, vmax=hi)
    conf = picture(axes[3], case.conf[view], cmap="magma", norm=LogNorm(1, 10))
    plane = camera_plane(together)  # the cases in ``together`` share the plane and the scale
    draw_cameras(axes[4], case, plane, size=2.4, lw=0.7)
    xlim, ylim = limits(together, plane, CAMERAS_W / H, margin=1.12)
    axes[4].set(xlim=xlim, ylim=ylim)
    axes[4].locator_params(axis="x", nbins=6, steps=[1, 2, 10])
    axes[4].locator_params(axis="y", nbins=4, steps=[1, 2, 10])
    axes[4].tick_params(labelsize=7, length=2, pad=1.5)
    axes[4].text(0.03, 0.96, "[cm]", transform=axes[4].transAxes, fontsize=7, va="top")
    for side in axes[4].spines.values():
        side.set(visible=True, linewidth=0.4, color=INK)
    if header:
        for ax, name in zip(axes, COLUMNS):
            ax.set_title(name, fontsize=8.5, pad=3)
    for ax, image, label, ticks in ((axes[2], depth, "[m]", None), (axes[3], conf, "", [1, 2, 5, 10])):
        box = ax.get_position()
        cax = fig.add_axes([box.x0 + 0.08 * box.width, box.y0 - 0.075 / height, 0.72 * box.width, 0.035 / height])
        bar = fig.colorbar(image, cax=cax, orientation="horizontal", ticks=ticks)
        bar.ax.tick_params(labelsize=7, length=1.5, pad=1)
        bar.ax.minorticks_off()
        if ticks:
            bar.ax.set_xticklabels([str(t) for t in ticks])
        bar.ax.text(1.05, 0.2, label, transform=bar.ax.transAxes, fontsize=7, va="center")
    y = 1 - (top - (0.2 if header else 0.05)) / height
    fig.text(0.002, y, title, fontsize=9, va="bottom")
    fig.text(0.998, y, case.summary(), fontsize=8.5, ha="right", va="bottom", color=INK)


def hidden_failure(clean: Case, stray: Case, view: int, out: Path) -> None:
    height, n = 3.6, len(stray.inputs)
    fig = plt.figure(figsize=(TEXT_WIDTH, height))
    gap = 0.045
    w = (TEXT_WIDTH - 0.04 - (n - 1) * gap) / n
    h = w * 392 / 518
    for k, im in enumerate(stray.inputs):  # the input images, the unrelated one first
        ax = fig.add_axes([(0.02 + k * (w + gap)) / TEXT_WIDTH, 1 - (0.19 + h) / height, w / TEXT_WIDTH, h / height])
        picture(ax, im, frame=DISTRACTOR if k == 0 else None)
    fig.text(0.002, 1 - 0.14 / height, "Input images, the distractor image framed in purple", fontsize=9, va="bottom")
    draw_row(fig, height, 1.17, clean, view, "(a) Without the distractor image", [clean, stray], header=True)
    draw_row(fig, height, 2.5, stray, view, "(b) With the distractor image in first position", [clean, stray], header=False)
    fig.legend(handles=camera_handles(3.5), loc="lower left", bbox_to_anchor=(-0.01, -0.022), ncol=2, fontsize=8)
    save(fig, out, "hidden_failure")


def other_failures(blur: Case, missed: Case, view: int, out: Path) -> None:
    height = 2.85
    fig = plt.figure(figsize=(TEXT_WIDTH, height))
    draw_row(fig, height, 0.38, blur, view, "(a) 50 px of blur added to all images", [blur], header=True)
    draw_row(fig, height, 1.71, missed, view, "(b) Borderline failure", [missed], header=False)
    fig.legend(handles=camera_handles(3.5), loc="lower left", bbox_to_anchor=(-0.01, -0.028), ncol=2, fontsize=8)
    save(fig, out, "other_failures")


def cover(clean: Case, stray: Case, out: Path) -> None:
    """Input images above, camera paths with and without the unrelated image below."""
    width, height = TEXT_WIDTH, TEXT_WIDTH * 9 / 16
    fig = plt.figure(figsize=(width, height))
    n, gap = 5, 0.06
    w = (width - (n - 1) * gap) / n
    h = w * 392 / 518
    chosen = [stray.inputs[i] for i in (0, 1, 3, 5, 8)]
    for k, im in enumerate(chosen):
        ax = fig.add_axes([k * (w + gap) / width, 1 - (h + 0.02) / height, w / width, h / height])
        picture(ax, im, frame=DISTRACTOR if k == 0 else None, lw=2.5)
    fig.text(w / 2 / width, 1 - (h + 0.07) / height, "distractor image", ha="center", va="top", fontsize=9, color=DISTRACTOR)
    plane = camera_plane([clean, stray])
    side = height - h - 0.62
    xlim, ylim = limits([clean, stray], plane, 1.5, margin=1.04, top=0.2)  # with space for the title
    for k, (case, title) in enumerate(((clean, "without the distractor image"), (stray, "with the distractor image"))):
        centre = width * (0.25 + 0.5 * k)
        ax = fig.add_axes([(centre - side * 0.75) / width, 0.26 / height, 1.5 * side / width, side / height])
        draw_cameras(ax, case, plane, size=5, lw=1.2)
        ax.set(xlim=xlim, ylim=ylim, xticks=[], yticks=[])
        for s in ax.spines.values():
            s.set_visible(False)
        fig.text(centre / width, (0.26 + side - 0.1) / height, title, ha="center", va="bottom", fontsize=10)
    fig.legend(handles=camera_handles(4.5), loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=9.5)
    save(fig, out, "cover")


def main(args) -> None:
    specs = {s.group_id: s for f in sorted(Path("results/manifests").glob("*.jsonl")) for s in read_manifest(f)}
    seqs = SequenceCache(args.data_root)
    clean, stray, blur, missed = (Case(n, specs, seqs, args.preds) for n in (CLEAN, STRAY, BLUR, MISSED))
    hidden_failure(clean, stray, args.view, args.out)
    other_failures(blur, missed, args.view, args.out)
    cover(clean, stray, args.out)


if __name__ == "__main__":
    args = arguments(
        __doc__,
        data_root=dict(type=Path, default=DEFAULT_DATA_ROOT, help="folder with the TUM sequences"),
        preds=dict(type=Path, default=Path("outputs/preds/float32_fr1_desk"), help="predictions of rerun_float32.py"),
        view=dict(type=int, default=4, help="which of the eight images to show (0 to 7)"),
    )
    main(args)
