import numpy as np
import pytest

from inkbench import bootstrap as B


def test_block_rows_keep_edge_blocks_and_independent_grid():
    score = np.arange(35, dtype=np.uint8).reshape(5, 7)[:, ::-1]
    mask = score % 3 != 0
    mask[:3, :3] = False
    grid = np.ones_like(mask)
    grid[3:, 3:6] = False
    ids, hist = B.hist_blocks(score, mask, block=3)
    np.testing.assert_array_equal(ids, np.arange(6))
    a = score.astype(np.float32)
    b = 2 * a - 10
    hp = B.hp_blocks(a, b, mask, block=3, grid_mask=grid, min_px=2)
    np.testing.assert_array_equal(hp.block_ids["sums"], [0, 1, 2, 3, 5])

    expected = []
    for i, (y, x) in enumerate(np.ndindex(2, 3)):
        area = np.s_[3 * y:3 * y + 3, 3 * x:3 * x + 3]
        m = mask[area]
        np.testing.assert_array_equal(hist[i], np.bincount(score[area][m], minlength=256))
        if grid[area].sum() >= 2:
            p, k = a[area][m], b[area][m]
            expected.append([len(p), p.sum(), k.sum(), p @ p, k @ k, p @ k])
    np.testing.assert_array_equal(hp.arrays["sums"], expected)


@pytest.mark.parametrize("kind", ["hist", "hp"])
def test_dense_bincount_inputs_fit_one_block_row(monkeypatch, kind):
    score = np.ones((17, 13), dtype=np.uint8)
    mask = np.ones_like(score, dtype=bool)
    block = 4
    bincount = np.bincount

    def bounded(values, *args, **kwargs):
        assert values.size <= block * score.shape[1]
        return bincount(values, *args, **kwargs)

    monkeypatch.setattr(np, "bincount", bounded)
    if kind == "hist":
        B.hist_blocks(score, mask, block=block)
    else:
        B.hp_blocks(score, score, mask, block=block, min_px=1)


def test_extra_rows_are_not_silently_ignored():
    mask = np.ones((8, 4), dtype=bool)
    score = np.zeros((9, 4), dtype=np.uint8)
    with pytest.raises(ValueError, match="shape"):
        B.hist_blocks(score, mask, block=4)
    with pytest.raises(ValueError, match="shape"):
        B.hp_blocks(score, score, mask, block=4)


def test_empty_selection_can_keep_grid_blocks():
    mask = np.zeros((5, 4), dtype=bool)
    score = np.ones_like(mask, dtype=np.float32)
    hp = B.hp_blocks(score, score, mask, block=4, grid_mask=~mask, min_px=4)
    np.testing.assert_array_equal(hp.block_ids["sums"], [0, 1])
    np.testing.assert_array_equal(hp.arrays["sums"], np.zeros((2, 6), np.intp), strict=True)
