"""models.py -- Probability models. 

Each has fit(windows, y) and predict(windows), where windows is the 
(N, 9, 9) array from the dataset and predict returns P(mine)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from inf_minesweeper.features import get_features, local_ratios
from inf_minesweeper.metrics import log_loss


class Constant:
    """Baseline: the same probability for every cell. With p=None it uses 
    the mien rate of the training rows"""
    
    def __init__(self, p: float | None = None) -> None:
        self.p = p
    
    def fit(self, windows, y):
        if self.p is None:
            self.p = float(np.mean(y))
        return self
    
    def predict(self, windows) -> np.ndarray:
        return np.full(len(windows), self.p)


class LocalRatio:
    """Baseline with nothing to learn: read each touching number on its own as 
    (mines it still needs) / (unknown cells around it), and average them. This 
    is the usual back-of-the-envelope estimate a player makes."""
    
    def fit(self, windows, y):
        return self
    
    def predict(self, windows) -> np.ndarray:
        return np.clip(np.nanmean(local_ratios(windows), axis=1), 0.01, 0.99)
    

class LogisticOneHot:
    """Interpretable linear baseline: L1-regularized logistic regression on the
    one-hot k x k window (no handcrafted features). The L1 penalty pushes
    weights to exactly zero, so the nonzero ones show which (cell, state) pairs
    a linear model uses.

    If `val` is given to `fit`, C is chosen from `Cs` by validation log-loss
    (like early stopping for the other models); otherwise `C` is used."""
    def __init__(self, k: int = 9, C: float = 0.01,
                 Cs: tuple[float, ...] = (0.001, 0.01, 0.1, 1.0),
                 max_iter: int = 200, tol: float = 1e-3) -> None:
        self.k, self.C, self.Cs = k, C, Cs
        self.max_iter, self.tol = max_iter, tol
        self.model: Any = None
        self.val_loss: dict[float, float] = {}

    def _new(self, C: float) -> LogisticRegression:
        return LogisticRegression(penalty="l1", C=C, solver="saga",
                                  max_iter=self.max_iter, tol=self.tol, random_state=0)

    def fit(self, windows, y, val=None) -> "LogisticOneHot":
        from inf_minesweeper.features import one_hot_sparse
        X = one_hot_sparse(windows, self.k)
        if val is None:
            self.model = self._new(self.C).fit(X, y)
            return self
        Xv = one_hot_sparse(val[0], self.k)
        models = {}
        for C in self.Cs:
            models[C] = self._new(C).fit(X, y)
            self.val_loss[C] = log_loss(np.asarray(val[1]), models[C].predict_proba(Xv)[:, 1])
        self.C = min(self.val_loss, key=self.val_loss.__getitem__)
        self.model = models[self.C]
        return self

    def predict(self, windows) -> np.ndarray:
        from inf_minesweeper.features import one_hot_sparse
        return self.model.predict_proba(one_hot_sparse(windows, self.k))[:, 1]

    @property
    def n_nonzero(self) -> int:
        return int((self.model.coef_ != 0).sum())

    def weights(self) -> np.ndarray:
        """(k, k, 13) weights by cell and state; the centre cell is all zero."""
        from inf_minesweeper.board import N_STATES
        c = self.model.coef_[0].reshape(self.k * self.k - 1, N_STATES)
        c = np.insert(c, (self.k * self.k) // 2, 0.0, axis=0)
        return c.reshape(self.k, self.k, N_STATES)


class LogisticFeatures:
    """Baseline: logistic regression on the 8 handcrafted features."""

    def __init__(self, C: float = 1.0) -> None:
        self.model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000))

    def fit(self, windows, y):
        self.model.fit(get_features(windows), y)
        return self

    def predict(self, windows) -> np.ndarray:
        return self.model.predict_proba(get_features(windows))[:, 1]

    def coefficients(self) -> dict[str, float]:
        from inf_minesweeper.features import FEATURE_NAMES
        return dict(zip(FEATURE_NAMES, self.model[-1].coef_[0]))
    

def tree_features(windows: np.ndarray, k: int = 5) -> np.ndarray:
    """One-hot k x k window plus the 8 handcrafted features, as float32."""
    from inf_minesweeper.features import one_hot
    oh = one_hot(windows, k)
    X = np.empty((len(windows), oh.shape[1] + 8), dtype=np.float32)
    X[:, :oh.shape[1]] = oh
    del oh
    X[:, oh_cols(k):] = get_features(windows)
    return X


def _group_sizes(sorted_group: np.ndarray) -> np.ndarray:
    """Row counts of consectuve groups in an array sorted by group ID"""
    return np.diff(np.flatnonzero(np.r_[True, sorted_group[1:] != sorted_group[:-1], True]))
    
    
def oh_cols(k: int) -> int:
    """Number of one-hot columns for a k x k window (centre excluded)."""
    from inf_minesweeper.board import N_STATES
    return (k * k - 1) * N_STATES


class GradientBoosted:
    """LightGBM on the one-hot k x k window plus the handcrafted features.

    fit(windows, y, val=(windows_val, y_val)) stops adding trees once the
    validation loss has not improved for `patience` rounds. The fitted object
    can be pickled and used as a simulate.py policy via its predict method.
    """

    def __init__(self, k: int = 5, patience: int = 100, loss: str = "bce", **params: Any) -> None:
        if loss not in ("bce", "soft", "rank"):
            raise ValueError(f"unknown loss fcn: {loss!r}")
        self.k = k
        self.patience = patience
        self.loss = loss
        self.params: dict[str, Any] = dict(
            n_estimators=3000, learning_rate=0.05, num_leaves=63,
            min_child_samples=100, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.5, verbose=-1)
        self.params.update(params)
        self.model: Any = None      # lgb.LGBM[Classifier, Regresssor, Ranker]

    def fit(self, windows, y, val=None, sample_weight=None, q=None, group=None) -> "GradientBoosted":
        """loss "bce" fits y (the original models); "soft" fits the oracle
        probability q with LightGBM's cross-entropy objective; "rank" fits
        lambdarank on grades from q (ranking.relevance), with NDCG@1 for early
        stopping, and needs `group` and val=(windows, y, q, group)."""
        try:
            import lightgbm as lgb
        except ImportError as e:
            raise ImportError(
                "GradientBoosted needs LightGBM: pip install 'inf_minesweeper[models]'"
            ) from e
        kw: dict[str, Any] = {}
        if self.loss == "rank":
            from inf_minesweeper.ranking import relevance
            if q is None or group is None:
                raise ValueError("loss='rank' needs q and group")
            if val is None or len(val) < 4:
                raise ValueError("loss='rank' needs val=(windows, y, q, group)")
            model = lgb.LGBMRanker(objective="lambdarank", **self.params)
            o = np.argsort(group, kind="stable")        # LighGBM needs contiguous groups
            ov = np.argsort(val[3], kind="stable")
            kw.update(
                group=_group_sizes(np.asarray(group)[o]),
                eval_X=tree_features(np.asarray(val[0])[ov], self.k),
                eval_y=relevance(np.asarray(val[2])[ov], np.asarray(val[3])[ov]),
                eval_group=[_group_sizes(np.asarray(val[3])[ov])],
                eval_at=[1],
                callbacks=[lgb.early_stopping(self.patience, verbose=False)])
            group, q = np.asarray(group), np.asarray(q)
            X, target = tree_features(windows[o], self.k), relevance(q[0], group[o])
            if sample_weight is not None:
                raise ValueError("loss='rank' does not take sample_weight")
            model.fit(X, target, **kw)
            self.model = model
            return self
        if self.loss == "soft":
            if q is None:
                raise ValueError("loss='soft' needs q")
            model = lgb.LGBMRegressor(objective="cross_entropy", **self.params)
            target = q
            val_target = None if val is None else (val[2] if len(val) >= 3 else None)
            if val is not None and val_target is None:
                raise ValueError("loss='soft' needs val=(windows, y, q[, group])")
        else:
            model = lgb.LGBMClassifier(**self.params)
            target = y
            val_target = None if val is None else val[1]
        if val is not None:
            kw["eval_X"] = tree_features(val[0], self.k)
            kw["eval_y"] = val_target
            kw["callbacks"] = [lgb.early_stopping(self.patience, verbose=False)]
        model.fit(tree_features(windows, self.k), target, sample_weight=sample_weight, **kw)
        self.model = model
        return self

    @property
    def n_trees(self) -> int:
        """Trees actually used: the early-stopping point, else all of them."""
        return int(self._fitted().best_iteration_ or self.params["n_estimators"])

    def predict(self, windows) -> np.ndarray:
        """P(mine), except for loss "rank": a ranker's scores carry no
        probability, so it returns sigmoid(-score), which orders the cells
        correctly (lower = safer) for guess_quality and simulate.py but is not
        calibrated."""
        X = tree_features(windows, self.k)
        loss = getattr(self, "loss", "bce")      # models saved before this option
        if loss == "rank":
            return 1.0 / (1.0 + np.exp(np.asarray(self._fitted().predict(X))))
        if loss == "soft":
            return np.clip(np.asarray(self._fitted().predict(X)), 0.0, 1.0)
        return np.asarray(self._fitted().predict_proba(X))[:, 1]

    def _fitted(self) -> Any:
        if self.model is None:
            raise RuntimeError("call fit() before using the model")
        return self.model
    

class ConvNeuralNet:
    """Convolutional network on the k x k window, k = 2 * layers + 1.

    Each 3x3 convolution has no padding, so every layer trims one cell from
    each side: a k x k window shrinks to a single output, the candidate cell.
    The network therefore sees exactly the k x k window, which makes `layers`
    the window-size knob (1 = 3x3, 2 = 5x5, 3 = 7x7, 4 = 9x9), the same
    question the LightGBM window sizes ask.

    Training: Adam on log-loss, a random rotation or reflection of every batch
    (the rules are the same in all 8 orientations), and early stopping on the
    validation loss, keeping the best epoch. Windows are one-hot encoded on
    the device batch by batch, so memory stays at one byte per cell.

    The fitted object pickles to the CPU and can be used as a simulate.py
    policy; call .to("cuda") after loading to predict on the GPU.
    
    `loss` picks the training target (fit then needs `q`, and for "listwise"
    also `group`):
      "bce"       log-loss against the true label y (the original models)
      "soft"      log-loss against the oracle's probability q: the same
                  target in expectation, with far less label noise
      "listwise"  "soft" plus rank_weight * expected_regret(tau), trained on
                  batches of whole positions (see ranking.py)
    `select` is what early stopping watches on the validation set: "loss"
    (log-loss) or "regret" (needs val=(W, y, q, group)). The default is
    "regret" for "listwise" and "loss" otherwise.
    """

    def __init__(self, layers: int = 4, width: int = 64, epochs: int = 30,
                 batch: int = 2048, lr: float = 2e-3, weight_decay: float = 1e-4,
                 patience: int = 3, augment: bool = True, device: str | None = None,
                 seed: int = 0, loss: str = "bce", tau: float = 1.0,
                 rank_weight: float = 10.0, select: str | None = None,) -> None:
        self.layers, self.width = layers, width
        self.epochs, self.batch, self.lr = epochs, batch, lr
        self.weight_decay, self.patience, self.augment = weight_decay, patience, augment
        self.seed = seed
        if loss not in ("bce", "soft", "listwise"):
            raise ValueError(f"unknown loss fcn: {loss!r}")
        self.loss, self.tau, self.rank_weight = loss, tau, rank_weight
        self.select = select or ("regret" if loss == "listwise" else "loss")
        self.symmetrize = False   # default for predict(); True averages 8 orientations
        self.device = device or _default_device()
        self.net: Any = None
        self.history: list[dict[str, float]] = []
        self.best_epoch = 0

    @property
    def k(self) -> int:
        return 2 * self.layers + 1

    # ---------------------------------------------------------------- fitting
    def fit(self, windows, y, val=None, 
            sample_weight=None, q=None, group=None) -> "ConvNeuralNet":
        """`q` (oracle probabilities) is needed for loss "soft" and
        "listwise", `group` (position ids, see ranking.position_ids) for
        "listwise". `val` is (windows, y), or (windows, y, q, group) to also
        report validation regret, which select="regret" requires."""
        try:
            import torch
        except ImportError as e:
            raise ImportError(
                "ConvNeuralNet needs PyTorch: pip install 'inf_minesweeper[models]'"
            ) from e
        import torch.nn.functional as F
        from inf_minesweeper.ranking import GroupBatches, expected_regret
        
        if self.loss != "bce" and q is None:
            raise ValueError(f"loss={self.loss!r} needs q")
        if self.loss == "listwise" and group is None:
            raise ValueError("loss='listwise' needs group")
        if self.select == "regret" and (val is None or len(val) < 4):
            raise ValueError("select='regret' needs val=(windows, y, q, group)")

        torch.manual_seed(self.seed)
        self.net = _build_net(self.layers, self.width).to(self.device)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr,
                               weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.3, patience=0)

        Xt = self._windows_tensor(windows)
        target = y if self.loss == "bce" else q
        yt = torch.as_tensor(np.asarray(target), dtype=torch.float32, device=self.device)
        qt = None if q is None else torch.as_tensor(np.asarray(q), dtype=torch.float32, device=self.device)
        wt = None
        if sample_weight is not None:   # validation stays unweighted
            wt = torch.as_tensor(np.asarray(sample_weight), dtype=torch.float32,
                                 device=self.device)
        gen = torch.Generator(device="cpu").manual_seed(self.seed)
        batches = gt = None
        if self.loss == "listwise":
            group = np.asarray(group)
            batches = GroupBatches(group, self.batch, seed=self.seed)
            gt = torch.as_tensor(group, dtype=torch.long, device=self.device)

        best, best_state, waited = np.inf, None, 0
        self.history = []
        for epoch in range(1, self.epochs + 1):
            self.net.train()
            if batches is None:
                order = torch.randperm(len(Xt), generator=gen).to(self.device)
                index_batches = (order[i:i + self.batch] for i in range(0, len(Xt), self.batch))
            else:
                index_batches = (torch.as_tensor(b, device=self.device) for b in batches.epoch())
            total = total_rank = 0.0
            for idx in index_batches:
                xb = Xt[idx]
                if self.augment:
                    xb = _random_symmetry(xb, gen)
                logits = self.net(_one_hot(xb)).flatten()
                if wt is None:
                    loss = F.binary_cross_entropy_with_logits(logits, yt[idx])
                else:
                    per_row = F.binary_cross_entropy_with_logits(logits, yt[idx], reduction="none")
                    loss = (per_row * wt[idx]).sum() / wt[idx].sum()
                if batches is not None:
                    assert gt is not None and qt is not None
                    _, local = torch.unique(gt[idx], return_inverse=True)
                    rank = expected_regret(logits, qt[idx], local, self.tau)
                    loss += self.rank_weight * rank
                    total_rank += rank.item() * len(idx)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)
            row = {"epoch": epoch, "train_loss": total / len(Xt)}
            if batches is not None:
                row["train_soft_regret"] = total_rank / len(Xt)
            if val is not None:
                pv = self.predict(val[0])
                row["val_loss"] = log_loss(val[1], pv)
                if len(val) >= 4:
                    from inf_minesweeper.metrics import guess_quality
                    row["val_regret"] = guess_quality(pv, val[2], val[3],np.zeros_like(val[3]))["regret"]
                score = row["val_regret"] if self.select == "regret" else row["val_loss"]
                sched.step(score)
                if score < best - 1e-5:
                    best, waited, self.best_epoch = score, 0, epoch
                    best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
                else:
                    waited += 1
            self.history.append(row)
            if val is not None and waited >= self.patience:
                break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        else:
            self.best_epoch = len(self.history)
        return self

    # ------------------------------------------------------------- prediction
    def predict(self, windows, symmetrize: bool | None = None) -> np.ndarray:
        """P(mine) for each window. With symmetrize=True, average over all 8
        rotations and reflections (8 times slower, usually better). If not
        given, the model's `symmetrize` attribute decides, so setting it
        before pickling makes a simulate.py policy use it too."""
        if symmetrize is None:
            symmetrize = self.symmetrize
        import torch

        net = self._fitted()
        net.eval()
        Xt = self._windows_tensor(windows)
        out = []
        with torch.no_grad():
            for i in range(0, len(Xt), 8 * self.batch):
                xb = Xt[i:i + 8 * self.batch]
                if symmetrize:
                    p = torch.stack([torch.sigmoid(net(_one_hot(s)).flatten())
                                     for s in _all_symmetries(xb)]).mean(0)
                else:
                    p = torch.sigmoid(net(_one_hot(xb)).flatten())
                out.append(p.cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)

    def to(self, device: str) -> "ConvNeuralNet":
        self.device = device
        if self.net is not None:
            self.net.to(device)
        return self

    # ---------------------------------------------------------------- helpers
    def _windows_tensor(self, windows):
        import torch
        from inf_minesweeper.loader import crop
        w = np.ascontiguousarray(crop(np.asarray(windows, dtype=np.uint8), self.k))
        return torch.as_tensor(w, device=self.device)

    def _fitted(self) -> Any:
        if self.net is None:
            raise RuntimeError("call fit() before using the model")
        return self.net

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        if self.net is not None:
            state["net"] = {k: v.detach().cpu() for k, v in self.net.state_dict().items()}
        state["device"] = "cpu"
        return state

    def __setstate__(self, state: dict) -> None:
        import multiprocessing
        import torch
        weights = state.pop("net")
        state.setdefault("symmetrize", False)   # models saved before this option
        for key, default in (("loss", "bce"), ("tau", 1.0), ("rank_weight", 10.0), ("select", "loss")):
            state.setdefault(key, default)      # models saved before ranking.py
        self.__dict__.update(state)
        self.net = None
        if weights is not None:
            self.net = _build_net(self.layers, self.width)
            self.net.load_state_dict(weights)
        if multiprocessing.current_process().name != "MainProcess":
            torch.set_num_threads(1)   # many simulate.py workers share the CPU


def _default_device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def _build_net(layers: int, width: int):
    import torch.nn as nn
    from inf_minesweeper.board import N_STATES
    mods: list = []
    c = N_STATES
    for _ in range(layers):
        mods += [nn.Conv2d(c, width, 3), nn.BatchNorm2d(width), nn.ReLU()]
        c = width
    mods += [nn.Conv2d(c, width, 1), nn.ReLU(), nn.Conv2d(width, 1, 1)]
    return nn.Sequential(*mods)


def _one_hot(xb):
    import torch.nn.functional as F
    from inf_minesweeper.board import N_STATES
    return F.one_hot(xb.long(), N_STATES).permute(0, 3, 1, 2).float()


def _random_symmetry(xb, gen):
    import torch
    r = int(torch.randint(4, (1,), generator=gen))
    xb = torch.rot90(xb, r, dims=(1, 2))
    if int(torch.randint(2, (1,), generator=gen)):
        xb = xb.flip(2)
    return xb


def _all_symmetries(xb):
    import torch
    for flip in (False, True):
        x = xb.flip(2) if flip else xb
        for r in range(4):
            yield torch.rot90(x, r, dims=(1, 2))
