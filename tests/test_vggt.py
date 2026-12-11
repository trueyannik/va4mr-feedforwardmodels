"""VGGT adapter checks. Skipped unless the ``[model]`` extra (torch + vggt) is installed.

The preprocessing test needs no weights or GPU. The forward test downloads the
checkpoint and only runs with ``VA4MR_RUN_VGGT=1`` (GPU box).
"""

import os

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
pytest.importorskip("vggt")

from vggt.utils.load_fn import load_and_preprocess_images  # noqa: E402

from va4mr.data.tum import DEFAULT_DATA_ROOT  # noqa: E402
from va4mr.models.vggt_model import preprocess_images  # noqa: E402

from .conftest import make_plane_group  # noqa: E402


def test_preprocessing_matches_vggt(tmp_path):
    rng = np.random.default_rng(0)
    images = [rng.integers(0, 255, (480, 640, 3), dtype=np.uint8) for _ in range(2)]
    paths = []
    for i, img in enumerate(images):
        p = tmp_path / f"{i}.png"
        Image.fromarray(img).save(p)
        paths.append(str(p))
    ours, tf = preprocess_images(images)
    theirs = load_and_preprocess_images(paths, mode="crop").numpy()
    assert ours.shape == theirs.shape == (2, 3, 392, 518)
    np.testing.assert_allclose(ours, theirs, atol=1e-6)
    assert (tf.width, tf.height) == (518, 392)


run_model = pytest.mark.skipif(
    os.environ.get("VA4MR_RUN_VGGT") != "1", reason="set VA4MR_RUN_VGGT=1 to run the real model"
)


@pytest.fixture(scope="module")
def vggt_model():
    from va4mr.models.vggt_model import VGGTModel

    return VGGTModel()


@run_model
def test_vggt_forward_shapes(vggt_model):
    from va4mr.evaluation import evaluate_group

    group = make_plane_group(n=4)  # random images: only shapes and finiteness are meaningful
    pred = vggt_model.predict(group)
    assert pred.w2c.shape == (4, 4, 4) and pred.K.shape == (4, 3, 3)
    assert pred.depth.shape == pred.depth_conf.shape == (4, 392, 518)
    assert pred.points.shape == (4, 392, 518, 3)
    assert np.all(pred.depth_conf >= 1.0)  # expp1 activation
    row, _ = evaluate_group(pred, group)
    assert np.isfinite(row["rre_mean"])


@run_model
@pytest.mark.skipif(not (DEFAULT_DATA_ROOT / "rgbd_dataset_freiburg1_xyz").is_dir(), reason="fr1_xyz not downloaded")
def test_vggt_on_fr1_xyz(vggt_model):
    """Real data, easy sequence: loose bounds that catch convention bugs (e.g. swapped w2c/c2w)."""
    from va4mr.data.groups import SequenceCache, fixed_stride_groups, load_group
    from va4mr.evaluation import evaluate_group

    seqs = SequenceCache()
    spec = fixed_stride_groups(seqs["fr1_xyz"], size=8, stride=10, max_groups=1)[0]
    group = load_group(spec, seqs)
    pred = vggt_model.predict(group)
    row, _ = evaluate_group(pred, group)
    print({k: round(v, 4) for k, v in row.items() if isinstance(v, float)})
    assert row["rre_mean"] < 5.0
    assert row["rte_mean"] < 30.0
    assert row["abs_rel"] < 0.2
    assert row["focal_err"] < 0.2


@run_model
@pytest.mark.skipif(not (DEFAULT_DATA_ROOT / "rgbd_dataset_freiburg1_xyz").is_dir(), reason="fr1_xyz not downloaded")
def test_vggt_on_perturbed_group(vggt_model):
    """WP2 smoke test: blur plus an inserted distractor gives a 9-view group that runs and evaluates."""
    from dataclasses import replace

    from va4mr.data.groups import SequenceCache, fixed_stride_groups, load_group
    from va4mr.evaluation import evaluate_group

    seqs = SequenceCache()
    seq = seqs["fr1_xyz"]
    spec = fixed_stride_groups(seq, size=8, stride=10, max_groups=1)[0]
    spec = replace(spec, scenario="smoke", perturbation=[
        {"type": "blur", "length_px": 30.0, "views": [3], "angle_deg": [45.0]},
        {"type": "distractor", "kind": "hard", "sequence": "fr1_xyz", "timestamp": seq.frames[-1].timestamp,
         "position": 0},
    ])
    group = load_group(spec, seqs)
    pred = vggt_model.predict(group)
    assert pred.size == 9
    row, views = evaluate_group(pred, group)
    print({k: round(v, 4) for k, v in row.items() if isinstance(v, float)})
    assert row["n_eval_views"] == 8 and row["n_views_model"] == 9
    assert np.isfinite(row["rre_mean"]) and np.isfinite(row["pt_err_rel"])
    assert views[0]["is_distractor"] and views[4]["blur_px"] == 30.0  # blur was applied before the insertion
