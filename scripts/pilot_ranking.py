"""Small CPU pilot: does training on q, or on whole positions, rank better?

Same train/test and fit/val splits as 02_modeling.ipynb, but a small CNN
(5x5, width 32) fitted on a subset of the fit games, so it runs on a laptop
CPU. The numbers are only for comparing the losses with each other; they are
not comparable to the full-size models.

    python scripts/pilot_ranking.py --fit-games 600 --epochs 6
"""

import argparse
import json
import time

import numpy as np
import torch

from inf_minesweeper.loader import load_npz, split_by_game
from inf_minesweeper.metrics import evaluate
from inf_minesweeper.models import ConvNeuralNet, Constant
from inf_minesweeper.ranking import position_ids

ap = argparse.ArgumentParser()
ap.add_argument("--fit-games", type=int, default=600)
ap.add_argument("--epochs", type=int, default=6)
ap.add_argument("--layers", type=int, default=2)
ap.add_argument("--width", type=int, default=32)
ap.add_argument("--runs", nargs="+", default=["bce", "soft", "listwise"],
                help="one or more runs, each loss[:key=value...], e.g. listwise:tau=0.3:rank_weight=1")
ap.add_argument("--out", default="results/tables/pilot_ranking.json")
args = ap.parse_args()
torch.set_num_threads(2)

d = load_npz("data/raw/guesses.npz")
W, y, q, game, pos = d["window"], d["mine"], d["q"], d["game"], d["position"]
group = position_ids(game, pos)
train, test = split_by_game(game)
fit, val = split_by_game(np.where(train, game, -1), test_frac=0.125, seed=1)
fit, val = fit & train, val & train
keep = np.random.default_rng(0).choice(np.unique(game[fit]), args.fit_games, replace=False)
fit &= np.isin(game, keep)
print(f"fit rows {fit.sum():,}, val rows {val.sum():,}, test rows {test.sum():,}", flush=True)

base = Constant().fit(W[fit], y[fit]).predict(W[test])
results = {}
for run in [r for arg in args.runs for r in arg.split(",")]:
    loss, *opts = run.split(":")             # e.g. listwise:tau=0.3:rank_weight=1:seed=1
    kw: dict = dict(loss=loss)
    for o in opts:
        k, v = o.split("=")
        kw[k] = int(v) if k == "seed" else float(v)
    t0 = time.time()
    m = ConvNeuralNet(layers=args.layers, width=args.width, epochs=args.epochs,
                      patience=2, device="cpu", **kw)
    m.fit(W[fit], y[fit], q=q[fit], group=group[fit],
          val=(W[val], y[val], q[val], group[val]))
    p = m.predict(W[test])
    r = evaluate(y[test], p, q[test], game[test], pos[test], baseline_p=base)
    r.update(best_epoch=m.best_epoch, minutes=(time.time() - t0) / 60)
    results[run] = r
    print(run, {k: round(v, 4) for k, v in r.items()}, flush=True)
    print("   history:", [{k: round(v, 4) for k, v in h.items()} for h in m.history], flush=True)

with open(args.out, "w") as f:
    json.dump(results, f, indent=1)