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


@pytest.mark.skipif(os.environ.get("VA4MR_RUN_VGGT") != "1", reason="set VA4MR_RUN_VGGT=1 to run the real model")
def test_vggt_forward_shapes():
    from va4mr.evaluation import evaluate_group
    from va4mr.models.vggt_model import VGGTModel

    group = make_plane_group(n=4)
    pred = VGGTModel().predict(group)
    assert pred.w2c.shape == (4, 4, 4) and pred.K.shape == (4, 3, 3)
    assert pred.depth.shape == pred.depth_conf.shape == (4, 392, 518)
    assert pred.points.shape == (4, 392, 518, 3)
    np.testing.assert_allclose(pred.w2c[0], np.eye(4), atol=1e-3)  # first view is the reference
    row, _ = evaluate_group(pred, group)
    assert np.isfinite(row["rre_mean"])
