import numpy as np
import pytest

from va4mr.data.groups import GroupSpec, SequenceCache, load_group, read_manifest, write_manifest
from va4mr.data.perturb import motion_blur, motion_blur_kernel
from va4mr.data.tum import TumSequence
from va4mr.evaluation import evaluate_group
from va4mr.models import OracleModel


def test_blur_kernel_shape_and_direction():
    assert motion_blur_kernel(1, 30.0).shape == (1, 1)
    k = motion_blur_kernel(9, 0.0)
    assert k.sum() == pytest.approx(1.0)
    c = k.shape[0] // 2
    assert k[c].sum() == pytest.approx(1.0)  # horizontal: all weight in the centre row
    assert (k[c] > 0).sum() in (9, 10, 11)  # about 9 px long (bilinear splat may touch the ends)
    np.testing.assert_allclose(motion_blur_kernel(9, 90.0), k.T, atol=1e-6)  # vertical = transposed


def test_motion_blur_smears_along_the_angle_only():
    img = np.zeros((40, 60, 3), dtype=np.uint8)
    img[:, 30:] = 255  # vertical edge
    assert np.array_equal(motion_blur(img, 0, 0.0), img)
    assert np.array_equal(motion_blur(np.full_like(img, 77), 15, 33.0), np.full_like(img, 77))
    horiz = motion_blur(img, 11, 0.0)
    assert ((horiz[20, :, 0] > 0) & (horiz[20, :, 0] < 255)).sum() >= 9  # edge spread over ~11 px
    vert = motion_blur(img, 11, 90.0)
    assert np.array_equal(vert, img)  # blur parallel to the edge changes nothing


def _base_spec(seq: TumSequence, idx: list[int], **kw) -> GroupSpec:
    return GroupSpec("g", seq.name, [seq.frames[i].timestamp for i in idx], **kw)


def test_load_group_with_blur(fake_tum):
    seqs = SequenceCache(fake_tum.parent)
    seq = seqs["fr3_fake"]
    clean = load_group(_base_spec(seq, [0, 2, 4]), seqs)
    p = {"type": "blur", "length_px": 15.0, "views": [1], "angle_deg": [20.0]}
    blurred = load_group(_base_spec(seq, [0, 2, 4], scenario="blur", perturbation=p), seqs)
    assert np.array_equal(blurred.images[0], clean.images[0])
    assert np.array_equal(blurred.images[2], clean.images[2])
    assert not np.array_equal(blurred.images[1], clean.images[1])
    assert [v["blur_px"] for v in blurred.view_info] == [0.0, 15.0, 0.0]
    np.testing.assert_array_equal(blurred.depth, clean.depth)  # ground truth is untouched


def test_distractor_from_other_scene(fake_tum_pair):
    a, b = fake_tum_pair
    seqs = SequenceCache(a.parent)
    seq, other = seqs["fr3_fake"], seqs["fr3_other"]
    clean = load_group(_base_spec(seq, [0, 3, 6, 9]), seqs)
    p = {"type": "distractor", "kind": "unrelated", "sequence": "fr3_other",
         "timestamp": other.frames[2].timestamp, "position": 2}
    g = load_group(_base_spec(seq, [0, 3, 6, 9], scenario="distractor", perturbation=p), seqs)
    assert g.size == 5
    assert g.eval_mask.tolist() == [True, True, False, True, True]
    assert np.array_equal(g.images[2], other.load_rgb(2))
    for k, v in enumerate([0, 1, 3, 4]):  # true views keep their order
        assert np.array_equal(g.images[v], clean.images[k])
        np.testing.assert_allclose(g.c2w[v], clean.c2w[k])
    assert np.isnan(g.c2w[2]).all()  # different world frame: no ground-truth pose
    assert g.view_info[2]["is_distractor"] and g.view_info[2]["sequence"] == "fr3_other"
    assert g.depth[2, 1, 1] == pytest.approx(3.0)


def test_distractor_from_same_sequence_keeps_pose(fake_tum_pair):
    a, _ = fake_tum_pair
    seqs = SequenceCache(a.parent)
    seq = seqs["fr3_fake"]
    p = {"type": "distractor", "kind": "hard", "sequence": "fr3_fake", "timestamp": seq.frames[11].timestamp,
         "position": 0}
    g = load_group(_base_spec(seq, [0, 1, 2], perturbation=p), seqs)
    np.testing.assert_allclose(g.c2w[0], seq.frames[11].c2w)
    assert g.eval_mask.tolist() == [False, True, True, True]


@pytest.mark.parametrize("position", [0, 2])
def test_oracle_on_distractor_group_has_zero_error(fake_tum_pair, position):
    a, _ = fake_tum_pair
    seqs = SequenceCache(a.parent)
    seq, other = seqs["fr3_fake"], seqs["fr3_other"]
    p = {"type": "distractor", "kind": "unrelated", "sequence": "fr3_other",
         "timestamp": other.frames[0].timestamp, "position": position}
    g = load_group(_base_spec(seq, [0, 3, 6, 9], perturbation=p), seqs)
    row, views = evaluate_group(OracleModel().predict(g), g)
    assert row["n_eval_views"] == 4 and row["n_views_model"] == 5
    assert row["rre_max"] < 1e-6 and row["abs_rel_group"] < 1e-6 and row["pt_err_rel"] < 1e-6
    assert [v["is_distractor"] for v in views] == [k == position for k in range(5)]
    assert "rre_mean" not in views[position] and np.isfinite(views[position - 1]["rre_mean"])


def test_perturbed_manifest_roundtrip(tmp_path):
    p = [{"type": "blur", "length_px": 5.0, "views": [0], "angle_deg": [1.5]},
         {"type": "distractor", "kind": "hard", "sequence": "fr1_xyz", "timestamp": 1.0, "position": 0}]
    spec = GroupSpec("g", "fr1_xyz", [0.5, 0.6], scenario="mixed", perturbation=p, info={"base_group": "b"})
    write_manifest([spec], tmp_path / "m.jsonl")
    assert read_manifest(tmp_path / "m.jsonl") == [spec]
