import numpy as np
import pytest

from inf_minesweeper.board import HIDDEN
from inf_minesweeper.metrics import guess_quality
from inf_minesweeper.ranking import GroupBatches, expected_regret, position_ids, relevance


def test_position_ids_are_dense_and_shared():
    game = np.array([5, 5, 5, 7, 7, 5])
    pos = np.array([0, 0, 1, 0, 0, 1])
    g = position_ids(game, pos)
    assert sorted(set(g)) == [0, 1, 2]
    assert g[0] == g[1] and g[2] == g[5] and g[3] == g[4] and len({g[0], g[2], g[3]}) == 3


def test_group_batches_cover_every_row_once_without_splitting():
    rng = np.random.default_rng(0)
    group = rng.permutation(np.repeat(np.arange(50), rng.integers(1, 40, 50)))
    gb = GroupBatches(group, batch=100, seed=1)
    seen = []
    for b in gb.epoch():
        seen.append(b)
        ids = set(group[b])
        for i in ids:                      # every position in the batch is whole
            assert (group[b] == i).sum() == (group == i).sum()
    rows = np.concatenate(seen)
    assert np.array_equal(np.sort(rows), np.arange(len(group)))
    assert not np.array_equal(np.concatenate(list(gb.epoch())), rows)   # reshuffled


def test_expected_regret_matches_hard_regret_at_small_tau():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(2)
    group = np.repeat(np.arange(30), 7)
    q = rng.random(len(group))
    p = rng.random(len(group))
    hard = guess_quality(p, q, group, np.zeros_like(group))["regret"]
    logit = np.log(p / (1 - p))
    soft = expected_regret(torch.tensor(logit), torch.tensor(q), torch.tensor(group),
                           tau=1e-4).item()
    assert soft == pytest.approx(hard, abs=1e-6)
    # larger tau spreads the choice, which can only add regret on average here
    assert expected_regret(torch.tensor(logit), torch.tensor(q), torch.tensor(group),
                           tau=5.0).item() > hard


def test_relevance_grades():
    q = np.array([0.10, 0.104, 0.12, 0.20, 0.50, 0.3, 0.3])
    g = np.array([0, 0, 0, 0, 0, 1, 1])
    assert relevance(q, g).tolist() == [3, 3, 2, 1, 0, 3, 3]


def _toy_positions(n_pos=300, size=12, seed=0):
    """Windows where the mine chance depends on how many hidden cells touch
    the candidate, grouped into positions."""
    rng = np.random.default_rng(seed)
    n = n_pos * size
    w = rng.integers(0, 9, size=(n, 9, 9), dtype=np.uint8)
    w[rng.random(w.shape) < 0.5] = HIDDEN
    w[:, 4, 4] = HIDDEN
    hidden = (w[:, 3:6, 3:6] == HIDDEN).sum(axis=(1, 2)) - 1
    q = np.clip(hidden / 8, 0.02, 0.98)
    y = (rng.random(n) < q).astype(np.float32)
    group = np.repeat(np.arange(n_pos), size)
    return w, y, q, group


@pytest.mark.parametrize("loss", ["soft", "listwise"])
def test_cnn_ranking_losses_train(loss):
    pytest.importorskip("torch")
    from inf_minesweeper.models import ConvNeuralNet
    w, y, q, group = _toy_positions()
    fit, val = group < 250, group >= 250
    model = ConvNeuralNet(layers=1, width=16, epochs=6, batch=240, device="cpu",
                          loss=loss).fit(
        w[fit], y[fit], q=q[fit], group=group[fit],
        val=(w[val], y[val], q[val], group[val]))
    p = model.predict(w[val])
    reg = guess_quality(p, q[val], group[val], np.zeros(val.sum()))["regret"]
    rand = guess_quality(np.random.default_rng(0).random(val.sum()), q[val], group[val],
                         np.zeros(val.sum()))["regret"]
    assert reg < 0.3 * rand
    assert "val_regret" in model.history[0]


def test_old_cnn_pickles_get_bce_defaults():
    pytest.importorskip("torch")
    import pickle
    from inf_minesweeper.models import ConvNeuralNet
    w, y, *_ = _toy_positions(n_pos=5)
    m = ConvNeuralNet(layers=1, width=4, epochs=1, device="cpu").fit(w, y)
    state = m.__getstate__()
    for k in ("loss", "tau", "rank_weight", "select"):
        del state[k]
    old = ConvNeuralNet.__new__(ConvNeuralNet)
    old.__setstate__(state)
    assert old.loss == "bce" and old.select == "loss"
    assert np.allclose(old.predict(w), m.predict(w), atol=1e-6)


@pytest.mark.parametrize("loss", ["soft", "rank"])
def test_lightgbm_variants_rank_cells(loss):
    pytest.importorskip("lightgbm")
    from inf_minesweeper.models import GradientBoosted
    w, y, q, group = _toy_positions(seed=3)
    rng = np.random.default_rng(4)
    shuffle = rng.permutation(len(group))           # rows need not arrive grouped
    w, y, q, group = w[shuffle], y[shuffle], q[shuffle], group[shuffle]
    fit, val = group < 250, group >= 250
    model = GradientBoosted(k=3, loss=loss, n_estimators=200, patience=20,
                            min_child_samples=10).fit(
        w[fit], y[fit], q=q[fit], group=group[fit],
        val=(w[val], y[val], q[val], group[val]))
    p = model.predict(w[val])
    assert ((p >= 0) & (p <= 1)).all()
    reg = guess_quality(p, q[val], group[val], np.zeros(val.sum()))["regret"]
    rand = guess_quality(rng.random(val.sum()), q[val], group[val], np.zeros(val.sum()))["regret"]
    assert reg < 0.3 * rand