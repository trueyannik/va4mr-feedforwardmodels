"""ETH3D loader, on small synthetic folders."""

import numpy as np
import pytest
from PIL import Image

from va4mr.data.eth3d import Eth3dSequence
from va4mr.data.groups import SequenceCache
from va4mr.data.tum import TumSequence


def write_eth3d(root, size, rgb_ts, gt_ts):
    (root / "rgb").mkdir(parents=True)
    (root / "depth").mkdir()
    w, h = size
    img = np.zeros((h, w, 3), np.uint8)
    img[..., 0], img[..., 1] = np.arange(w) % 256, (np.arange(h) % 256)[:, None]
    for t in rgb_ts:
        Image.fromarray(img).save(root / f"rgb/{t:.6f}.png")
        Image.fromarray((np.arange(h * w).reshape(h, w) % 60000).astype(np.uint16)).save(root / f"depth/{t:.6f}.png")
    for kind in ("rgb", "depth"):
        (root / f"{kind}.txt").write_text("".join(f"{t:.9f} {kind}/{t:.6f}.png\n" for t in rgb_ts))
    (root / "groundtruth.txt").write_text(
        "# timestamp tx ty tz qx qy qz qw\n" + "".join(f"{t:.9f} {t:.6f} 0 0 0 0 0 1\n" for t in gt_ts))
    (root / "calibration.txt").write_text("726.0 726.0 354.6 186.5\n")
    return root


def test_crop_moves_the_principal_point_with_the_pixels(tmp_path):
    ts = 10 + np.arange(4) * 0.0737
    seq = Eth3dSequence(write_eth3d(tmp_path / "sfm_x", (743, 465), ts, ts))
    rgb, depth = seq.load_rgb(0), seq.load_depth(0)
    assert rgb.shape == (458, 739, 3) and depth.shape == (458, 739)
    assert rgb[0, 0, 0] == 2 and rgb[0, 0, 1] == 3  # first kept pixel was (x, y) = (2, 3)
    assert depth[0, 0] == pytest.approx((3 * 743 + 2) / 5000)
    np.testing.assert_allclose(seq.K[:2, 2], [352.6, 183.5])


def test_images_without_their_own_pose_are_dropped(tmp_path):
    ts = 10 + np.arange(6) * 0.0737
    gt = np.delete(ts, 3) + 2e-5  # image 3 was not registered; stamps differ by 0.02 ms like in the data
    seq = Eth3dSequence(write_eth3d(tmp_path / "sfm_x", (743, 465), ts, gt))
    assert seq.pose_per_image
    np.testing.assert_allclose(seq.timestamps, np.delete(ts, 3), atol=1e-6)
    np.testing.assert_allclose(seq.c2w[:, 0, 3], np.delete(ts, 3), atol=1e-4)  # every image has its own pose


def test_motion_capture_poses_are_interpolated_like_tum(tmp_path):
    ts = 10 + np.arange(20) * 0.0369
    gt = np.arange(9.9, 11.0, 0.01)
    gt = gt[(gt < 10.2) | (gt > 10.4)]  # a dropout of 0.2 s
    seq = Eth3dSequence(write_eth3d(tmp_path / "table_x", (739, 458), ts, gt))
    assert not seq.pose_per_image
    k = np.argmax(np.diff(gt))
    inside = (ts > gt[k]) & (ts < gt[k + 1])  # between the last pose before and the first after the dropout
    assert inside.sum() >= 5
    assert len(seq) == (~inside).sum()
    np.testing.assert_allclose(seq.c2w[:, 0, 3], seq.timestamps, atol=1e-5)
    np.testing.assert_allclose(seq.K[:2, 2], [354.6, 186.5])  # no crop


def test_sequence_cache_picks_the_loader_by_folder(tmp_path, fake_tum):
    ts = 10 + np.arange(3) * 0.0737
    write_eth3d(tmp_path / "eth" / "sfm_x", (743, 465), ts, ts)
    assert isinstance(SequenceCache(tmp_path / "eth")["sfm_x"], Eth3dSequence)
    assert type(SequenceCache(fake_tum.parent)[fake_tum.name]) is TumSequence
