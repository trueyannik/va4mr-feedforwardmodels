"""π³ adapter checks.

The resize and intrinsics tests need nothing extra. The comparison with π³'s own loader
needs torch and the π³ code; the forward tests download the weights and only run with
``VA4MR_RUN_PI3=1`` (GPU box).
"""

import os

import numpy as np
import pytest
from PIL import Image

from va4mr.data.tum import DEFAULT_DATA_ROOT
from va4mr.geometry import fit_intrinsics, rotation_angle_deg, unproject_depth
from va4mr.image_ops import pi3_resize_transform

from .conftest import make_plane_group


def test_pi3_resize_transform():
    tf = pi3_resize_transform(640, 480)
    assert (tf.width, tf.height) == (574, 434) and tf.resample == "lanczos"
    for w, h in [(640, 480), (1280, 720), (500, 1000)]:
        tf = pi3_resize_transform(w, h)
        assert tf.width % 14 == 0 and tf.height % 14 == 0 and tf.width * tf.height <= 255_000
        assert abs(tf.width / tf.height - w / h) < 0.05
    img = np.zeros((480, 640, 3), np.uint8)
    assert pi3_resize_transform(640, 480).apply_image(img).shape == (434, 574, 3)


def test_fit_intrinsics_recovers_K():
    rng = np.random.default_rng(0)
    S, H, W = 2, 434, 574
    K = np.tile(np.eye(3), (S, 1, 1))
    K[:, 0, 0], K[:, 1, 1] = [470.9, 300.0], [474.7, 310.0]
    K[:, 0, 2], K[:, 1, 2] = (W - 1) / 2, (H - 1) / 2
    depth = rng.uniform(1.0, 4.0, (S, H, W))
    pts = unproject_depth(depth, K)
    np.testing.assert_allclose(fit_intrinsics(pts), K, rtol=1e-9)
    # noise on the points, and low-confidence garbage, barely move the fit
    noisy = pts * (1 + rng.normal(0, 0.002, pts.shape))
    conf = np.ones((S, H, W))
    bad = rng.random((S, H, W)) < 0.1
    noisy[bad] = rng.uniform(-3, 3, (bad.sum(), 3)) + [0, 0, 4]
    conf[bad] = 1e-4
    np.testing.assert_allclose(fit_intrinsics(noisy, conf)[:, [0, 1], [0, 1]], K[:, [0, 1], [0, 1]], rtol=0.01)


def test_preprocessing_matches_pi3(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("pi3")
    from pi3.utils.basic import load_images_as_tensor

    from va4mr.models.pi3_model import preprocess_images

    rng = np.random.default_rng(0)
    images = [rng.integers(0, 255, (480, 640, 3), dtype=np.uint8) for _ in range(2)]
    for i, img in enumerate(images):
        Image.fromarray(img).save(tmp_path / f"{i}.png")
    ours, tf = preprocess_images(images)
    theirs = load_images_as_tensor(str(tmp_path), verbose=False).numpy()
    assert ours.shape == theirs.shape == (2, 3, 434, 574)
    np.testing.assert_allclose(ours, theirs, atol=1e-6)


run_model = pytest.mark.skipif(os.environ.get("VA4MR_RUN_PI3") != "1", reason="set VA4MR_RUN_PI3=1 to run π³")
need_xyz = pytest.mark.skipif(
    not (DEFAULT_DATA_ROOT / "rgbd_dataset_freiburg1_xyz").is_dir(), reason="fr1_xyz not downloaded"
)


@pytest.fixture(scope="module")
def pi3_model():
    pytest.importorskip("torch")
    pytest.importorskip("pi3")
    from va4mr.models.pi3_model import Pi3Model

    return Pi3Model()


def _xyz_group():
    from va4mr.data.groups import SequenceCache, fixed_stride_groups, load_group

    seqs = SequenceCache()
    spec = fixed_stride_groups(seqs["fr1_xyz"], size=8, stride=10, max_groups=1)[0]
    return load_group(spec, seqs), seqs


@run_model
def test_pi3_forward_shapes(pi3_model):
    from va4mr.evaluation import evaluate_group

    group = make_plane_group(n=4)  # random images: only shapes and finiteness are meaningful
    pred = pi3_model.predict(group)
    assert pred.w2c.shape == (4, 4, 4) and pred.K.shape == (4, 3, 3)
    assert pred.depth.shape == pred.depth_conf.shape == (4, 434, 574)
    assert pred.points.shape == (4, 434, 574, 3)
    assert np.all((pred.depth_conf >= 0) & (pred.depth_conf <= 1)) and np.all(pred.depth > 0)
    row, _ = evaluate_group(pred, group)
    assert np.isfinite(row["rre_mean"])


@run_model
@need_xyz
def test_pi3_on_fr1_xyz(pi3_model):
    """Real data, easy sequence: loose bounds that catch convention bugs (e.g. swapped w2c/c2w)."""
    from va4mr.evaluation import evaluate_group

    group, _ = _xyz_group()
    pred = pi3_model.predict(group)
    row, _ = evaluate_group(pred, group)
    print({k: round(v, 4) for k, v in row.items() if isinstance(v, float)})
    assert row["rre_mean"] < 5.0
    assert row["rte_mean"] < 30.0
    assert row["abs_rel"] < 0.2
    assert row["focal_err"] < 0.2
    # world points = poses applied to local points, and the local points follow the fitted pinhole camera
    misfit = np.linalg.norm(pred.depth_points() - pred.points, axis=-1) / pred.depth
    print("pinhole misfit of the local points (median, relative to depth):", round(float(np.median(misfit)), 4))
    assert np.median(misfit) < 0.05


@run_model
@need_xyz
def test_pi3_is_permutation_equivariant(pi3_model):
    """No reference view: reversing the input order gives the same relative poses and depths."""
    from dataclasses import replace

    group, _ = _xyz_group()
    pred = pi3_model.predict(group)
    rev = list(range(group.size))[::-1]
    group_rev = replace(group, images=[group.images[i] for i in rev])
    pred_rev = pi3_model.predict(group_rev)
    w2c_rev = pred_rev.w2c[np.argsort(rev)]  # back to the original order
    rot = [rotation_angle_deg((pred.w2c[i] @ pred.c2w[0])[:3, :3].T @ (w2c_rev[i] @ np.linalg.inv(w2c_rev[0]))[:3, :3])
           for i in range(1, group.size)]
    print("relative-rotation difference after reversing the order (deg):", np.round(rot, 3))
    assert max(rot) < 1.0
    d, d_rev = pred.depth, pred_rev.depth[np.argsort(rev)]
    ratio = np.median(d / d_rev)  # the global scale may differ
    assert np.median(np.abs(d / (ratio * d_rev) - 1)) < 0.02


@run_model
@need_xyz
def test_pi3_on_perturbed_group(pi3_model):
    """Blur plus a distractor in first position: a 9-view group that runs and evaluates."""
    from dataclasses import replace

    from va4mr.data.groups import fixed_stride_groups, load_group
    from va4mr.evaluation import evaluate_group

    _, seqs = _xyz_group()
    seq = seqs["fr1_xyz"]
    spec = fixed_stride_groups(seq, size=8, stride=10, max_groups=1)[0]
    spec = replace(spec, scenario="smoke", perturbation=[
        {"type": "blur", "length_px": 30.0, "views": [3], "angle_deg": [45.0]},
        {"type": "distractor", "kind": "hard", "sequence": "fr1_xyz", "timestamp": seq.frames[-1].timestamp,
         "position": 0},
    ])
    group = load_group(spec, seqs)
    pred = pi3_model.predict(group)
    assert pred.size == 9
    row, views = evaluate_group(pred, group)
    assert row["n_eval_views"] == 8 and np.isfinite(row["rre_mean"]) and np.isfinite(row["pt_err_rel"])
    assert views[0]["is_distractor"]
