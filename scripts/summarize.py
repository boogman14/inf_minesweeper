"""Print simulate.py's summary for saved datasets, without replaying any games.

    python scripts/summarize.py data/raw/guesses.npz
    python scripts/summarize.py data/raw/eval/*.npz --table
    python scripts/summarize.py data/raw/shift_p022.npz --config

By default each file gets the same report `python -m inf_minesweeper.simulate`
prints after generating it. With --table, the files are compared one row
each. Files made before the guessed-cell statistics were logged
(game_pick_q_sum, game_pick_q_n, game_regret_sum), such as guesses.npz, get
the report without them.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from inf_minesweeper.simulate import report

PICK_KEYS = ("game_pick_q_sum", "game_pick_q_n", "game_regret_sum")


def load(path: str) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def summary(data: dict[str, np.ndarray]) -> str:
    """simulate.report, skipping the guessed-cell line if the file lacks it."""
    if all(k in data for k in PICK_KEYS):
        return report(data)
    n = len(data["game_seed"])
    filled = {**data, **{k: np.zeros(n) for k in PICK_KEYS if k not in data}}
    lines = [s for s in report(filled).splitlines() if not s.startswith("guessed cells:")]
    lines.append("guessed cells: not recorded in this file")
    return "\n".join(lines)


def table_row(path: str, data: dict[str, np.ndarray]) -> list[str]:
    positions = len(np.unique(np.stack([data["game"], data["position"]]), axis=1).T)
    pick = regret = np.nan
    if "game_pick_q_n" in data and data["game_pick_q_n"].sum() > 0:
        n = data["game_pick_q_n"].sum()
        pick = data["game_pick_q_sum"].sum() / n
        regret = data["game_regret_sum"].sum() / n
    cfg = json.loads(str(data["config"]))
    return [
        path,
        f"{len(data['game_seed']):,}",
        f"{positions:,}",
        f"{len(data['q']):,}",
        f"{cfg['density']:.2f}",
        f"{data['game_cleared'].mean():.1f}",
        f"{data['game_locked'].mean():.2f}",
        f"{data['game_score'].mean():.1f}",
        "" if np.isnan(pick) else f"{pick:.3f}",
        "" if np.isnan(regret) else f"{regret:.3f}",
    ]


def print_table(rows: list[list[str]]) -> None:
    head = ["file", "games", "positions", "rows", "density",
            "cleared", "locked", "score", "mine chance", "regret"]
    widths = [max(len(r[i]) for r in [head] + rows) for i in range(len(head))]
    fmt = "  ".join(f"{{:{'<' if i == 0 else '>'}{w}}}" for i, w in enumerate(widths))
    print(fmt.format(*head))
    print(fmt.format(*("-" * w for w in widths)))
    for r in rows:
        print(fmt.format(*r))


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("paths", nargs="+", help=".npz files written by simulate.py")
    ap.add_argument("--table", action="store_true", help="one row per file")
    ap.add_argument("--config", action="store_true", help="also print each file's settings")
    args = ap.parse_args()

    rows = []
    for i, path in enumerate(args.paths):
        data = load(path)
        if args.table:
            rows.append(table_row(path, data))
            continue
        if i:
            print()
        print(f"== {path} ({os.path.getsize(path) / 1e6:.1f} MB)")
        if args.config:
            print("config:", json.loads(str(data["config"])))
        print(summary(data))
    if args.table:
        print_table(rows)


if __name__ == "__main__":
    main()