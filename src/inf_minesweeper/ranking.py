"""ranking.py -- Helpers for training models to rank the candidates of a position.

At a forced guess the policy takes the candidate with the lowest predicted
probability, so only the order of the candidates within one position matters
for play. Log-loss scores every cell on its own. The helpers here let a model
train on whole positions instead:

- `position_ids` gives every row the id of its position.
- `GroupBatches` yields batches made of whole positions.
- `expected_regret` is a smooth version of the regret of the model's pick.
- `relevance` turns oracle probabilities into the integer grades LightGBM's
  ranker needs.
"""

from __future__ import annotations

from typing import Iterator

import numpy as np


def position_ids(game, position) -> np.ndarray:
    """Dense id 0..P-1 for each (game, position) pair, one per row."""
    _, inv = np.unique(np.stack([np.asarray(game), np.asarray(position)]),
                       axis=1, return_inverse=True)
    return inv.ravel()


class GroupBatches:
    """Batches of row indices that never split a position.

    Every epoch the positions are shuffled and packed into batches of about
    `batch` rows (a batch ends at the first position boundary at or past
    `batch`). A position larger than `batch` gets a batch of its own.
    """

    def __init__(self, group: np.ndarray, batch: int, seed: int = 0) -> None:
        group = np.asarray(group)
        self.order = np.argsort(group, kind="stable")          # rows by position
        sizes = np.bincount(group)
        self.sizes = sizes[sizes > 0]
        self.starts = np.r_[0, np.cumsum(self.sizes)[:-1]]
        self.batch = batch
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.sizes)

    def epoch(self) -> Iterator[np.ndarray]:
        perm = self.rng.permutation(len(self.sizes))
        sizes, starts = self.sizes[perm], self.starts[perm]
        # positions of each row in the shuffled order
        offsets = np.repeat(starts - np.r_[0, np.cumsum(sizes)[:-1]], sizes)
        rows = self.order[np.arange(sizes.sum()) + offsets]
        ends = np.cumsum(sizes)
        cut, b0 = [], 0
        for i, e in enumerate(ends):
            if e - b0 >= self.batch or i == len(ends) - 1:
                cut.append(e)
                b0 = e
        b0 = 0
        for e in cut:
            yield rows[b0:e]
            b0 = e


def expected_regret(logits, q, group, tau: float = 1.0):
    """Mean over positions of sum_i pi_i * (q_i - min q), a torch scalar.

    pi = softmax(-logits / tau) within each position: the probability that a
    "soft" version of the policy picks cell i. As tau -> 0 this is the exact
    regret of the model's pick; larger tau gives smoother gradients that reach
    every candidate, not only the current pick.

    `group` must be a LongTensor of ids 0..G-1 for the positions in the batch.
    """
    import torch

    G = int(group.max()) + 1
    z = -logits / tau
    zmax = torch.full((G,), -torch.inf, device=z.device, dtype=z.dtype)
    zmax = zmax.scatter_reduce(0, group, z.detach(), reduce="amax")
    e = torch.exp(z - zmax[group])
    denom = torch.zeros(G, device=z.device, dtype=z.dtype).index_add(0, group, e)
    pi = e / denom[group]
    qmin = torch.full((G,), torch.inf, device=q.device, dtype=q.dtype)
    qmin = qmin.scatter_reduce(0, group, q, reduce="amin")
    reg = torch.zeros(G, device=z.device, dtype=z.dtype).index_add(
        0, group, pi * (q - qmin[group]))
    return reg.mean()


def relevance(q, group, cuts=(0.005, 0.05, 0.15)) -> np.ndarray:
    """Integer grade per row for LightGBM's lambdarank: 3 for a cell within
    0.005 of its position's safest, then 2, 1 and 0 as the gap to the safest
    passes each value in `cuts`."""
    q, group = np.asarray(q, dtype=np.float64), np.asarray(group)
    best = np.full(group.max() + 1, np.inf)
    np.minimum.at(best, group, q)
    gap = q - best[group]
    return (len(cuts) - np.searchsorted(np.asarray(cuts), gap, side="left")).astype(np.int32)