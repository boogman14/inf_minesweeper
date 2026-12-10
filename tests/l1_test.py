import numpy as np

from inf_minesweeper.board import HIDDEN
from inf_minesweeper.features import one_hot, one_hot_sparse
from inf_minesweeper.models import LogisticOneHot


def _windows(n=600, seed=0):
    rng = np.random.default_rng(seed)
    w = rng.integers(0, 9, (n, 9, 9), dtype=np.uint8)
    w[rng.random(w.shape) < 0.5] = HIDDEN
    w[:, 4, 4] = HIDDEN
    return w


def test_sparse_matches_dense():
    w = _windows(50)
    for k in (3, 5, 9):
        assert np.array_equal(one_hot_sparse(w, k).toarray(), one_hot(w, k))


def test_fit_predict_and_weights():
    w = _windows()
    y = (w[:, 3, 4] == HIDDEN).astype(np.uint8)          # depends on one (cell, state) pair
    m = LogisticOneHot(Cs=(0.01, 1.0)).fit(w[:500], y[:500], val=(w[500:], y[500:]))
    p = m.predict(w)
    assert p.shape == (len(w),) and np.all((p > 0) & (p < 1))
    assert m.C in (0.01, 1.0) and set(m.val_loss) == {0.01, 1.0}
    wt = m.weights()
    assert wt.shape == (9, 9, 13) and np.all(wt[4, 4] == 0)
    assert abs(wt[3, 4, HIDDEN]) == np.abs(wt).max()     # the informative pair has the largest weight
    