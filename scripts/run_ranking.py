"""Full-size ranking experiment: retrain with soft labels and ranking losses,
then score each model on the fixed test set and in 1,000 self-play games.

Every model uses the same data and splits as the originals in
02_modeling.ipynb (train/test seed 0, fit/val seed 1) and the same
architecture; only the training target changes. Self-play uses the same
evaluation seeds as every other guesser (300,000 to 300,999, epsilon 0), so
scores are paired game by game with the originals in data/raw/eval/.

Models and self-play games are saved and reused, so a rerun only does what is
missing. Run from the repo root, after unzipping the v1.0 data and models:

    python scripts/run_ranking.py                       # everything
    python scripts/run_ranking.py --only cnn9_soft      # one model
    python scripts/run_ranking.py --no-selfplay         # test set only

Writes results/tables/ranking.csv and results/tables/ranking_seeds.csv.
"""

from __future__ import annotations
from typing import Any

import argparse
import os
import pickle
import time

import numpy as np
import pandas as pd

from inf_minesweeper.loader import load_npz, split_by_game
from inf_minesweeper.metrics import evaluate
from inf_minesweeper.models import Constant, ConvNeuralNet, GradientBoosted
from inf_minesweeper.ranking import position_ids

PICKLES, EVAL = "results/pickles", "data/raw/eval"
SEED0, GAMES = 300_000, 1000

# base name -> (constructor taking a seed, original model it is compared with)
MODELS = {
    "cnn9_soft":        (lambda seed: ConvNeuralNet(layers=4, loss="soft", seed=seed), "cnn9_sym"),
    "cnn9_bce":         (lambda seed: ConvNeuralNet(layers=4, loss="bce", seed=seed), "cnn9_sym"),
    "cnn9_list":        (lambda seed: ConvNeuralNet(layers=4, loss="listwise", tau=0.3,
                                               rank_weight=0.3, seed=seed), "cnn9_sym"),
    
    "lgb5_soft":        (lambda seed: GradientBoosted(k=5, loss="soft", **_lgb_seed(seed)), "lgb5"),
    "lgb5_rank":        (lambda seed: GradientBoosted(k=5, loss="rank", **_lgb_seed(seed)), "lgb5"),
}

FIRST_SEED = {"cnn9_bce": 1}


def _lgb_seed(seed: int) -> dict:
    """Seed 0 keeps LightGBM's default, as the original `lgb5` used."""
    return {} if seed == 0 else {"random_state": seed}


def run_name(base: str, seed: int) -> str:
    return base if seed == 0 else f"{base}_s{seed}"


def _shrink(model):
    """Tiny version of a model, for --smoke."""
    if isinstance(model, ConvNeuralNet):
        model.layers, model.width, model.epochs = 1, 8, 1
    else:
        model.params["n_estimators"] = 5
    return model


def main() -> None:
    global PICKLES_OUT, EVAL, GAMES, MODELS
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="comma-separated model names")
    ap.add_argument("--seed", default="0",
                    help="comma-separated seeds, e.g. 0,1,2; seed 0 keeps the plain name")
    ap.add_argument("--no-selfplay", action="store_true")
    ap.add_argument("--workers", type=int, default=None, help="self-play processes")
    ap.add_argument("--smoke", action="store_true",
                    help="check the script runs: tiny models, 4 games, files under /tmp")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seed.split(",")]
    bases = args.only.split(",") if args.only else list(MODELS)
    runs = {run_name(b, s): (b, s) for b in bases for s in seeds
            if s >= FIRST_SEED.get(b, 0)}           # name -> (base, seed)
    if args.smoke:
        import shutil
        tmp = "/tmp/run_ranking_smoke"
        os.makedirs(f"{tmp}/eval", exist_ok=True)
        for orig in {m[1] for m in MODELS.values()}:     # reuse the originals' files
            shutil.copy(f"{EVAL}/{orig}.npz", f"{tmp}/eval/{orig}.npz")
        PICKLES_OUT, EVAL, GAMES = tmp, f"{tmp}/eval", 4
        MODELS = {n: (lambda seed, c=c: _shrink(c(seed)), o) for n, (c, o) in MODELS.items()}
    else:
        PICKLES_OUT = PICKLES

    d = load_npz("data/raw/guesses.npz")
    W, y, q, game, pos = d["window"], d["mine"], d["q"], d["game"], d["position"]
    group = position_ids(game, pos)
    train, test = split_by_game(game)
    fit, val = split_by_game(np.where(train, game, -1), test_frac=0.125, seed=1)
    fit, val = fit & train, val & train                     # as in 02_modeling.ipynb
    if args.smoke:
        fit &= np.isin(game, np.unique(game[fit])[:40])
        val &= np.isin(game, np.unique(game[val])[:20])
        test &= np.isin(game, np.unique(game[test])[:20])
    val_tuple = (W[val], y[val], q[val], group[val])
    base = Constant().fit(W[train], y[train]).predict(W[test])


    def load_or_fit(name: str):
        path = f"{PICKLES_OUT}/{name}.pkl"
        if os.path.exists(path):
            with open(path, "rb") as f:
                return pickle.load(f)
        t0 = time.time()
        base, seed = runs[name]
        model = MODELS[base][0](seed).fit(W[fit], y[fit], val=val_tuple, q=q[fit], group=group[fit])
        if isinstance(model, ConvNeuralNet):
            model.symmetrize = True
        print(f"{name}: fitted in {(time.time() - t0) / 60:.1f} min", flush=True)
        with open(path, "wb") as f:
            pickle.dump(model, f)
        return model


    def load_original(name: str):
        with open(f"{PICKLES}/{name}.pkl", "rb") as f:
            model = pickle.load(f)
        if isinstance(model, ConvNeuralNet):
            model.symmetrize = True
        return model


    def self_play(name: str, model) -> dict | None:
        path = f"{EVAL}/{name}.npz"
        if not os.path.exists(path):
            if args.no_selfplay:
                return None
            from inf_minesweeper.simulate import Config, run
            workers = args.workers
            if isinstance(model, ConvNeuralNet):
                model.to("cpu")              # workers are separate CPU processes
            data = run(games=GAMES, first_seed=SEED0, cfg=Config(epsilon=0.0),
                       workers=workers, policy=model.predict)
            np.savez_compressed(path, allow_pickle=False, **data)
        with np.load(path) as f:
            return {k: f[k] for k in f.files if k.startswith("game_")}


    def selfplay_stats(sp: dict) -> dict:
        n = sp["game_pick_q_n"].sum()
        return dict(sp_regret=sp["game_regret_sum"].sum() / n,
                    sp_mine_chance=sp["game_pick_q_sum"].sum() / n,
                    score=sp["game_score"].mean())


    def paired(sp: dict, ref: dict) -> tuple[float, float]:
        """Mean score difference over the same seeds, and its 95% half-width."""
        a = dict(zip(sp["game_seed"], sp["game_score"]))
        b = dict(zip(ref["game_seed"], ref["game_score"]))
        diff = np.array([a[s] - b[s] for s in a if s in b])
        return diff.mean(), 1.96 * diff.std(ddof=1) / np.sqrt(len(diff))


    rows = []
    originals = sorted({MODELS[b][1] for b, _ in runs.values()})
    for name in originals + list(runs):
        is_orig = name in originals
        model = load_original(name) if is_orig else load_or_fit(name)
        p = model.predict(W[test])
        r = evaluate(y[test], p, q[test], game[test], pos[test], baseline_p=base)
        row: dict[str, Any] = dict(model=name, 
                                   base=runs[name][0] if name in runs else {"cnn9_sym": "cnn9_bce", "lgb5": "lgb5_bce"}[name],
                                   compared_with="" if is_orig else MODELS[runs[name][0]][1],
                                   test_regret=r["regret"], 
                                   agreement=r["agreement"],
                                   excess=r["excess"], 
                                   gap_closed=r["gap_closed"], 
                                   ece=r["ece"])
        if name.endswith("_rank"):           # a ranker's outputs are not probabilities
            row.update(excess=np.nan, gap_closed=np.nan, ece=np.nan)
        sp = self_play(name, model)
        if sp is not None:
            row.update(selfplay_stats(sp))
            row["ratio"] = row["sp_regret"] / row["test_regret"]
            if not is_orig:
                ref = self_play(MODELS[runs[name][0]][1], None)
                if ref is not None:
                    row["score_diff"], row["score_diff_ci"] = paired(sp, ref)
        rows.append(row)
        print({k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)

    out_dir = "/tmp/run_ranking_smoke" if args.smoke else "results/tables"
    path = f"{out_dir}/ranking.csv"
    out = pd.DataFrame(rows)
    
    if os.path.exists(path):
        old = pd.read_csv(path)
        out = pd.concat([old[~old.model.isin(out.model)], out], ignore_index=True)
    out = out.sort_values(["base", "model"]).reset_index(drop=True)
    out.to_csv(path , index=False, float_format="%.4f")
    print(out.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    
    summary = (out.groupby("base")[["test_regret", "sp_regret", "ratio", "score"]].agg(["mean", "std", "count"]))
    print(summary.round(3))
    summary.to_csv(f"{out_dir}/ranking_seeds.csv")


if __name__ == "__main__":   # self-play workers re-import this file
    main()