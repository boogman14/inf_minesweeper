# Data and models

The simulated datasets and trained models behind every result in this
project are attached to the
[v1.0 release](https://github.com/boogman14/inf_minesweeper/releases/tag/v1.0),
and the models and self-play games added in `04_ranking.ipynb` to the 
[v1.1 release](https://github.com/boogman14/inf_minesweeper/releases/tag/v1.1)
not tracked in git. With them, every notebook runs with `RUN_EXPENSIVE = False`
and reproduces the published numbers without simulating or training anything.

| Release | Asset | Contents |
| --- | --- | --- |
| v1.0 | `inf_minesweeper_data_v1.0.zip` | `data/raw/` and `data/processed/`: 30 datasets and 2 flag files, about 70 MB |
| v1.0 | `inf_minesweeper_models_v1.0.zip` | `results/pickles/`: 28 trained models |
| v1.0 | `SHA256SUMS` | Checksums of the two zips |
| v1.1 | `inf_minesweeper_ranking_v1.1.zip` | 15 trained models in `results/pickles/` and their self-play games in `data/raw/eval` |
| v1.1 | `SHA256SUMS` | Checksum of the zip |

## Download

From the repo root, so the files land where the notebooks expect them:

```bash
gh release download v1.0 --repo boogman14/inf_minesweeper
sha256sum -c SHA256SUMS
unzip inf_minesweeper_data_v1.0.zip
unzip inf_minesweeper_models_v1.0.zip

# only needed for 04_ranking.ipynb's models and self-play games
gh release download v1.1 --repo boogman14/inf_minesweeper --clobber
sha256sum -c SHA256SUMS
unzip inf_minesweeper_ranking_v1.1.zip
```

Without the GitHub CLI, download the files from the release page, or:

```bash
base=https://github.com/boogman14/inf_minesweeper/releases/download/v1.0
curl -LO $base/inf_minesweeper_data_v1.0.zip
curl -LO $base/inf_minesweeper_models_v1.0.zip
curl -LO $base/inf_minesweeper_ranking_v1.1.zip
curl -LO $base/SHA256SUMS
```

## Datasets

Every dataset comes from `simulate.py` and has the same row format (below).
All games are endless mode, played in a 7×7 block of sectors and scored on the
inner 5×5. Seed ranges never overlap, so no game appears in two datasets.

| Files | Games | Seeds | Density | Who makes the forced guesses | Rows | Used for |
| --- | --- | --- | --- | --- | --- | --- |
| `raw/guesses.npz` | 5,000 | 0–4,999 | 0.21 | Oracle, random 10% of the time | 2,063,361 | Training and test data for every model |
| `raw/shift_p020.npz` | 1,000 | 100,000–100,999 | 0.20 | Oracle, random 10% of the time | 238,579 | Density shift |
| `raw/shift_p022.npz` | 1,000 | 100,000–100,999 | 0.22 | Oracle, random 10% of the time | 841,424 | Density shift |
| `raw/played/<guesser>.npz` (6 files) | 1,000 each | 200,000–200,999 | 0.21 | The named guesser, always | 329,179–500,654 | Policy shift; `lgb5`, `cnn9_sym` and `oracle` are also the extra training data for one round of DAgger and its control |
| `raw/eval/<guesser>.npz` (30 files) | 1,000 each | 300,000–300,999 | 0.21 | The named guesser, always | 334,166–524,325 | Self-play scores of all guessers, including the DAgger, control, weighting and ranking models |
| `raw/dagger/<model>_round<r>.npz` (6 files) | 1,000 each | Round 1: 400,000–400,999; round 2: 410,000–410,999; round 3: 420,000–420,999 | 0.21 | The model from round r − 1 | 459,976–536,053 | Training data added in round r of multi-round DAgger |
| `processed/missed_<model>.npz` (2 files) | | | | | 2,682,660 | Weighting experiment (below) |

Guesser names: `random`, `oracle`, `logistic` (8 features), `lgb5`
(LightGBM 5×5), `cnn9` and `cnn9_sym` (CNN 9×9, plain and symmetrized), and
the retrained models `*_dagg`, `*_ctrl` and `hard_{lgb,cnn}_w{1,3,10}`,
and the CNNs retrained with other targets, `cnn9_soft`, `cnn9_soft_s{1..7}`
and `cnn9_bce_s{1..7}`, described in the README. `played/` holds the first
six; `eval/` holds `random`, `oracle`, `logistic`, `lgb5`, `cnn9_sym`, the ten
retrained models and, from v1.1, the 15 CNNs with other targets.

A game with no forced guess contributes no rows, so a dataset's rows can come
from slightly fewer games than it played (4,996 of 5,000 in
`guesses.npz`, 994 to 1,000 of 1,000 elsewhere). Its per-game arrays still
cover every game.

Each `processed/missed_<model>.npz` holds one array, `missed` (bool), with
one flag per row of the pooled training data used in the weighting
experiment. The rows come in this order: the 3,500 fit games of
`guesses.npz`, then the 7/8 of the games of `played/lgb5.npz`,
`played/cnn9_sym.npz` and `played/oracle.npz` used for fitting
(`split_by_game(game, test_frac=0.125, seed=2)`). A flag is True for every
row of a position where the original model (LightGBM 5×5, or the symmetrized
CNN 9×9) picked a cell whose oracle probability is more than 0.1 above the
safest cell's: 32.4% of rows for LightGBM, 13.7% for the CNN.

### File format

Every dataset file has the same keys: one array per candidate row, one per
game, and the settings it was simulated with.

Each row is one candidate cell at a forced-guess position: a position where
no hidden cell is provably safe. Every candidate at the position gets a row,
not only the cell that was guessed.

| Key | Shape | Type | Meaning |
| --- | --- | --- | --- |
| `window` | (rows, 9, 9) | uint8 | Visible states around the candidate, which is at the center |
| `mine` | (rows,) | uint8 | 1 if the candidate is a mine |
| `q` | (rows,) | float64 | Exact mine probability from the oracle; NaN when the position exceeded its search budget |
| `x`, `y` | (rows,) | int32 | The candidate's board coordinates (y grows downward) |
| `position` | (rows,) | int32 | Forced-guess position id; rows with the same id are one position's candidates |
| `chosen` | (rows,) | bool | True for the candidate that was guessed |
| `game` | (rows,) | int64 | Game id, equal to the game's seed |

The per-game arrays are aligned with `game_seed`, one entry per game played:

| Key | Type | Meaning |
| --- | --- | --- |
| `game_seed` | int64 | The game's seed |
| `game_guesses` | int64 | Forced guesses made |
| `game_random_guesses` | int64 | How many of them were random (the 10% exploration) |
| `game_mines_hit` | int64 | Mines revealed, each locking its sector |
| `game_certain_moves` | int64 | Moves made by the solver and oracle without guessing |
| `game_dropped_cells` | int64 | Candidates whose position exceeded the oracle's search budget |
| `game_pick_q_sum`, `game_pick_q_n` | float64 | Sum and count of the oracle probabilities of the guessed cells; their ratio is the mean mine chance of the guesses |
| `game_regret_sum` | float64 | Sum over guesses of the guessed cell's probability minus the safest cell's |
| `game_sectors`, `game_cleared`, `game_locked` | int64 | Scored sectors (the inner 5×5), and how many were cleared and locked |
| `game_cleared_mines`, `game_locked_mines`, `game_all_mines` | int64 | Mines in cleared, locked and all scored sectors |
| `game_score` | float64 | Mines in cleared sectors minus 5 per locked sector |
| `config` | string | The simulation settings |

`guesses.npz` was generated before the `game_pick_q_*` and `game_regret_sum`
arrays were added and does not have them.

Window states:

| Value | State |
| --- | --- |
| 0–8 | Revealed number |
| 9 | Hidden |
| 10 | Flagged |
| 11 | Mine that was hit (its sector is locked) |
| 12 | Wrong flag, marked when its sector locked |

`raw/guesses.npz` predates keeping rows without an oracle probability: the
3.4% of candidates whose position exceeded the search budget are absent from
it. Every other dataset keeps them with `q = NaN`. `loader.load` drops them
by default; pass `unscored=True` to keep them. See "Missing data" in the
README.

Loading:

```python
from inf_minesweeper.loader import load, split_by_game, crop

d = load("data/raw/guesses.npz")
train, test = split_by_game(d["game"])      # 4,000 / 1,000 games
X5 = crop(d["window"], 5)                   # 5x5 windows from the stored 9x9
```

## Models

`results/pickles/` holds every model the notebooks train, pickled after
training.

| Files | Model |
| --- | --- |
| `logistic.pkl` | Logistic regression on the 8 handcrafted features |
| `l1_logistic.pkl` | L1 logistic regression on the one-hot 9×9 window (`LogisticOneHot`) |
| `lgb3.pkl`, `lgb5.pkl`, `lgb7.pkl` | LightGBM on 3×3, 5×5 and 7×7 windows |
| `cnn3.pkl`, `cnn5.pkl`, `cnn7.pkl`, `cnn9.pkl` | CNN on 3×3 to 9×9 windows |
| `cnn5_sym.pkl`, `cnn7_sym.pkl`, `cnn9_sym.pkl` | The same CNNs with `symmetrize = True` |
| `lgb5_dagg.pkl`, `cnn9_dagg.pkl` | One round of DAgger |
| `lgb5_ctrl.pkl`, `cnn9_ctrl.pkl` | Its control: the same amount of oracle-played data |
| `lgb5_dagg_r{1,2,3}.pkl`, `cnn9_dagg_r{1,2,3}.pkl` | Multi-round DAgger, rounds 1 to 3 |
| `hard_lgb_w{1,3,10}.pkl`, `hard_cnn_w{1,3,10}.pkl` | Missed positions weighted 1 (control), 3 and 10 |
| `cnn9_soft.pkl`, `cnn9_soft_s{1..7}.pkl` | CNN 9×9 fitted to the oracle's probability `q` (`loss="soft"`), seeds 0–7 (v1.1) |
| `cnn9_bce_s{1..7}.pkl` | CNN 9×9 fitted to the label `y` as before, seeds 1–7: seed controls for `cnn9_sym` (v1.1) |

Every model has `predict(windows)`, which returns mine probabilities:

```python
import pickle
from inf_minesweeper.loader import load

with open("results/pickles/cnn9_sym.pkl", "rb") as f:
    model = pickle.load(f)

d = load("data/raw/guesses.npz")
p = model.predict(d["window"][:1000])
```

- **Install the package first** (`pip install -e ".[models]"`). The pickles
  refer to classes in `inf_minesweeper.models`, and loading them reliably
  needs the library versions in `requirements.txt`.
- **Only load pickles you trust.** Unpickling can run arbitrary code. Check
  the zip against `SHA256SUMS` before you load anything from it.
- The v1.1 models need the v1.1 code or later; the v1.0 models load with either.

## Regenerating the data

Every dataset can be regenerated exactly from its seeds:

```bash
python -m inf_minesweeper.simulate --games 5000 --out data/raw/guesses.npz
python -m inf_minesweeper.simulate --games 1000 --first-seed 100000 --density 0.20 --out data/raw/shift_p020.npz
python -m inf_minesweeper.simulate --games 1000 --first-seed 100000 --density 0.22 --out data/raw/shift_p022.npz
python -m inf_minesweeper.simulate --games 1000 --first-seed 200000 --epsilon 0 \
    --policy results/pickles/lgb5.pkl --out data/raw/played/lgb5.npz
```

`notebooks/02_modeling.ipynb` regenerates the rest, along with the models,
when their files are missing, and `scripts/run_ranking.py` regenerates the v1.1 models and their self-play games. Simulated games replay exactly; the LightGBM
models retrain exactly; CNN training on a GPU is not deterministic, so
retrained CNNs, and the games they play, differ slightly from the released
ones.

## License

The datasets and models are released under
[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
You may share and adapt them for any purpose if you give credit, for example:

> Jacob C. Boughter, *Learning to Guess in Infinite Minesweeper* (dataset and
> models), v1.1, 2026. https://doi.org/10.5281/zenodo.25077141

The code is under Apache 2.0 (see `LICENSE`). The app screenshots in
`data/screenshots/` are tracked in the repo, are not part of the release, and
are not covered by either license.