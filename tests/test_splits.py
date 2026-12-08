"""Train/test splits never put frames of one recipe step (a run) on both sides."""
import numpy as np
import pandas as pd
import pytest

from plasma_oes.predict import group_folds, make_folds, nearest_train_gap, steps_shared, target_mask


@pytest.fixture
def frames():
    rng = np.random.default_rng(1)
    index = np.sort(rng.choice(200_000, 4_000, replace=False))
    step = index // 5
    split = rng.choice(["train", "val", "test"], step.max() + 1, p=[0.8, 0.1, 0.1])[step]
    mixes = np.array(["Ar", "Ar/O2", "CF4/O2", "SF6/O2", "CF4/SF6/O2", "O2"])
    return pd.DataFrame({"index": index, "step": step, "pos": index % 5, "block": index // 5000,
                         "split": split, "gas_mix": mixes[(index // 40_000) % 6],
                         "dc_ok": rng.random(index.size) > 0.02})


@pytest.mark.parametrize("scheme", ["step", "block", "authors"])
def test_no_recipe_step_on_both_sides(frames, scheme):
    folds = make_folds(frames, scheme, seed=0)
    assert folds
    assert steps_shared(frames, folds) == 0
    for tr, te in folds:
        assert len(np.intersect1d(tr, te)) == 0


@pytest.mark.parametrize("scheme", ["step", "block"])
def test_kfold_covers_every_frame_once(frames, scheme):
    folds = make_folds(frames, scheme, seed=0)
    tested = np.concatenate([te for _, te in folds])
    assert len(folds) == 5
    assert np.array_equal(np.sort(tested), np.arange(len(frames)))


def test_group_folds_are_balanced_and_reproducible():
    groups = np.repeat(np.arange(100), 5)
    a = group_folds(groups, 5, seed=3)
    b = group_folds(groups, 5, seed=3)
    assert all(np.array_equal(x[1], y[1]) for x, y in zip(a, b))
    assert {len(np.unique(groups[te])) for _, te in a} == {20}
    assert group_folds(np.zeros(10), 5, seed=0) == []           # one group cannot be split


def test_authors_split_uses_shipped_labels(frames):
    (tr, te), = make_folds(frames, "authors", seed=0)
    assert set(frames["split"].iloc[tr]) == {"train"}
    assert set(frames["split"].iloc[te]) == {"test"}


def test_nearest_train_gap():
    gap = nearest_train_gap(np.array([0, 10, 20]), np.array([3, 10, 19, 40]))
    assert gap.tolist() == [3, 0, 1, 20]


def test_target_masks(frames):
    ar = target_mask(frames, "Ar")
    assert set(frames.loc[ar, "gas_mix"]) == {"Ar", "Ar/O2"}
    mixed_o2 = target_mask(frames, "O2+")
    assert "O2" not in set(frames.loc[mixed_o2, "gas_mix"])
    assert target_mask(frames, "dc_ok").sum() == frames["dc_ok"].sum()


def test_time_blocks_are_5000_frames_on_real_data_and_shrink_on_small_data():
    from plasma_oes.dataset import block_frames
    assert block_frames(812_500) == 5000                  # 163 blocks on the real timeline
    small = block_frames(5_995)                           # the synthetic stand-in
    assert small % 5 == 0 and 25 <= small < 5000 and 5_995 // small >= 100
