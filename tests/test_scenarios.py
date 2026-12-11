import numpy as np
import pytest

from va4mr.data.groups import GroupSpec, SequenceCache, SequenceOverlap, group_overlap, load_group, overlap_stats
from va4mr.data.scenarios import (
    bin_label,
    blur_groups,
    distractor_groups,
    find_hard_distractor,
    isolated_groups,
    make_rng,
    overlap_groups,
    select_bases,
)


def test_bin_label():
    assert bin_label(0.0) == "0-0.2"
    assert bin_label(0.19) == "0-0.2"
    assert bin_label(0.2) == "0.2-0.4"
    assert bin_label(0.69) == "0.4-0.7"
    assert bin_label(0.7) == "0.7-1"
    assert bin_label(1.0) == "0.7-1"
    assert bin_label(float("nan")) is None


def test_overlap_stats():
    M = np.array([[np.nan, 0.9, 0.0], [0.8, np.nan, 0.1], [0.0, 0.2, np.nan]])
    st = overlap_stats(M)
    assert st["overlap_ref_min"] == 0.0  # view 2 -> view 0
    assert st["overlap_min"] == 0.0
    assert st["overlap_mean"] == pytest.approx(2.0 / 6)
    # best partners (symmetric min): view 0 -> 0.8, view 1 -> 0.8, view 2 -> 0.1
    assert st["overlap_best_min"] == pytest.approx(0.1)


def test_sequence_overlap_matches_group_overlap(fake_tum_pair):
    a, _ = fake_tum_pair
    seqs = SequenceCache(a.parent)
    seq = seqs["fr3_fake"]
    idx = [0, 4, 8, 11]
    spec = GroupSpec("g", seq.name, [seq.frames[i].timestamp for i in idx])
    ov = SequenceOverlap(seq)
    assert overlap_stats(ov.matrix(idx)) == pytest.approx(group_overlap(load_group(spec, seqs)))
    M = ov.matrix([0, 4, 8])
    assert ov.max_mutual(0, [4, 8]) == pytest.approx(max(M[0, 1], M[1, 0], M[0, 2], M[2, 0]))


def test_overlap_groups_respect_sharing(fake_tum_pair):
    a, _ = fake_tum_pair
    seq = SequenceCache(a.parent)["fr3_fake"]
    specs, stats = overlap_groups(seq, SequenceOverlap(seq), size=3, strides=(1, 2, 4), step=1, per_bin=3, max_shared=1)
    assert specs and sum(stats["selected"].values()) == len(specs)
    assert len({s.group_id for s in specs}) == len(specs)
    frames = [set(s.timestamps) for s in specs]
    for i in range(len(frames)):
        for j in range(i + 1, len(frames)):
            assert len(frames[i] & frames[j]) <= 1
    for s in specs:
        assert s.scenario == "overlap" and s.info["overlap_bin"] == bin_label(s.info["overlap_min"])
    again, _ = overlap_groups(seq, SequenceOverlap(seq), size=3, strides=(1, 2, 4), step=1, per_bin=3, max_shared=1)
    assert again == specs  # deterministic


def _clean_bases(n_groups: int = 6, size: int = 4) -> list[GroupSpec]:
    """Groups of a fake sequence; consecutive ones share half their frames, like the WP1 manifest."""
    return [
        GroupSpec(f"seqA_clean_{k}", "seqA", [float(t) for t in range(2 * k, 2 * k + size)], info={"start": 2 * k})
        for k in range(n_groups)
    ] + [GroupSpec("seqB_clean_0", "seqB", [0.0, 1.0, 2.0, 3.0])]


def test_select_bases_shares_no_frames():
    bases = select_bases(_clean_bases(), per_seq=10)
    a = [set(b.timestamps) for b in bases if b.sequence == "seqA"]
    assert len(a) >= 2 and all(not (x & y) for i, x in enumerate(a) for y in a[i + 1:])
    assert sum(b.sequence == "seqB" for b in bases) == 1
    assert select_bases(_clean_bases(), per_seq=10) == bases


def test_blur_groups_vary_only_the_length():
    bases = _clean_bases(2)[:2]
    specs = blur_groups(bases, lengths=(5, 30), modes=("one", "all"))
    assert len(specs) == 2 * (1 + 2 * 2)
    clean = [s for s in specs if s.perturbation is None]
    assert len(clean) == 2 and all(s.info["blur_px"] == 0 for s in clean)
    for base in bases:
        for mode in ("one", "all"):
            vs = [s for s in specs if s.info["base_group"] == base.group_id and s.info["blur_mode"] == mode]
            assert [s.perturbation["length_px"] for s in vs] == [5.0, 30.0]
            assert len({str((s.perturbation["views"], s.perturbation["angle_deg"])) for s in vs}) == 1
            views = vs[0].perturbation["views"]
            if mode == "all":
                assert views == [0, 1, 2, 3]
            else:
                assert len(views) == 1 and views[0] != 0  # never the reference view
    # seeded per base group: the same base gives the same blur regardless of the other bases
    assert blur_groups(bases[1:], lengths=(5, 30)) == [s for s in specs if s.info["base_group"] == bases[1].group_id]


def test_distractor_groups(fake_tum_pair):
    a, _ = fake_tum_pair
    seqs = SequenceCache(a.parent)
    seq = seqs["fr3_fake"]
    base = GroupSpec("fr3_fake_clean_0", "fr3_fake", [seq.frames[i].timestamp for i in (0, 1, 2, 3)])
    overlaps = {"fr3_fake": SequenceOverlap(seq)}

    # the fake sequence is 0.4 s long: no frame is 3 s away, so there is no hard distractor
    specs, stats = distractor_groups([base], seqs, overlaps, unrelated_pool=("fr3_fake", "fr3_other"))
    assert stats["no_hard_distractor"] == {"fr3_fake": 1}
    assert [s.group_id.split("__")[1] for s in specs] == ["distr_clean", "distr_unrelated_first", "distr_unrelated_middle"]
    unrel = specs[1:]
    assert {s.perturbation["sequence"] for s in unrel} == {"fr3_other"}  # the base's own sequence is excluded
    assert len({s.perturbation["timestamp"] for s in unrel}) == 1  # same frame at both positions
    assert [s.perturbation["position"] for s in unrel] == [0, 2]
    for s in specs[1:]:
        assert load_group(s, seqs).size == 5

    # with relaxed thresholds a frame of the same sequence is accepted
    specs, stats = distractor_groups([base], seqs, overlaps, kinds=("hard",), min_gap_s=0.2, max_overlap=1.01)
    assert not stats["no_hard_distractor"]
    hard = [s for s in specs if s.perturbation]
    assert len(hard) == 2 and all(s.perturbation["sequence"] == "fr3_fake" for s in hard)
    ts = hard[0].perturbation["timestamp"]
    assert min(abs(ts - t) for t in base.timestamps) >= 0.2
    assert 0 <= hard[0].info["distractor_overlap"] < 1.01


def test_find_hard_distractor_rejects_overlapping_frames(fake_tum_pair):
    a, _ = fake_tum_pair
    seq = SequenceCache(a.parent)["fr3_fake"]
    ts = [seq.frames[i].timestamp for i in (0, 1)]
    # every frame of the fake sequence sees the same plane, so nothing passes a strict threshold
    assert find_hard_distractor(seq, SequenceOverlap(seq), ts, make_rng(0, "x"), min_gap_s=0.2) is None


def test_isolated_groups(fake_tum_pair):
    a, _ = fake_tum_pair
    seq = SequenceCache(a.parent)["fr3_fake"]
    ov = SequenceOverlap(seq)
    # every fake frame sees the same plane: nothing is isolated at a strict threshold
    specs, stats = isolated_groups(seq, ov, size=3, strides=(1, 2), step=1)
    assert specs == [] and stats["candidates"] == 0
    # with the threshold above any overlap, every candidate counts as isolated
    specs, stats = isolated_groups(seq, ov, size=3, strides=(1, 2), step=1, max_best=1.01, per_seq=3, max_shared=1)
    assert 0 < len(specs) <= 3 and stats["selected"] == len(specs)
    for s in specs:
        assert s.scenario == "isolated" and s.info["n_isolated"] == 3
        assert s.info["overlap_best_min"] < 1.01
