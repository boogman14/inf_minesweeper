# Learning to Guess in Infinite Minesweeper

Author: Jacob C. Boughter, EIT

Last update: 23/12/2026

DOI [10.5281/zenodo.25077141](https://doi.org/10.5281/zenodo.25077141)

Final project for a course on math techniques in data science. Minesweeper 
bots are usually hand-coded constraint solvers. This project asks a different 
question: when no safe move can be deduced, how well can a model that sees 
only a local window of the board estimate the probability that a hidden cell
is a mine?

The game modeled here is Infinite Minesweeper: an unbounded board, split into
8×8 sectors. A sector is cleared when all of its mines are flagged correctly.

The project models the game's **endless mode**. Revealing a mine locks that
mine's sector for good: nothing in it can be revealed or flagged again, its
incorrect flags are marked, and what was already revealed stays visible as
clues for neighboring sectors. Openings that spread from other sectors stop at
its edge. Play continues elsewhere. A hardcore mode, where one mine ends the
game, is also available (`mode="hardcore"`).

In the app, a locked sector reopens once the sectors around it are solved.
This project leaves locked sectors locked: the aim is to measure how good each
guess is, and a lock that can be undone would blur that.

Scoring: a cleared sector earns one point per mine in it, as in the app. A
locked sector is lost permanently. The app has no further penalty; this
project subtracts 5 points per locked sector (`lock_penalty` on `Board`) so
that a bad guess costs more than the points it forfeits.

## Questions

1. How close can a model trained on a k×k window get to the exact mine
   probability on cells that require a guess?
2. How does that accuracy change as the window grows from 3×3 to 9×9?
3. Does a better probability estimate raise the game score (more sectors
   cleared, fewer locked)?

### Answers

1. The 9×9 CNN closes 70% of the log-loss gap between a constant and the 
   exact oracle; its guesses hit a mine 25.1% of the time against the 
   oracle's 21.7%.
2. LightGBM stops improving after 5×5 (48%); the CNN keeps improving to 
   9×9 (32% → 60% → 66% → 70%), with diminishing returns.
3. Yes: in 1,000 self-play games the CNN captures 91% of the oracle's score 
   lead over random guessing, LightGBM 76%, an 8-feature logistic regression 
   67%. Every model's regret in its own games is about 1.7× its test-set regret, 
   and neither DAgger nor reweighting changes that ratio. Training the CNN on 
   the oracle's probabilities instead of the true labels halves its regret, on 
   the test set and in self-play alike; the ratio holds, and the score change is within noise.

## Status

| Module | Purpose | State |
| --- | --- | --- |
| `board.py` | Infinite board, endless and hardcore rules, sectors, scoring, terminal game | Done |
| `solver.py` | Deterministic solver that plays every simple certain move; full-game autoplay | Done |
| `oracle.py` | Exact mine probability for every frontier cell | Done |
| `screenshots.py` | Reads cleared sectors from app screenshots (light or dark theme, sector lines on) | Done |
| `simulate.py` | Plays games and logs forced-guess positions as data | Done |
| `loader.py` | Loads the dataset, splits by game, crops windows | Done |
| `features.py` | Handcrafted features, one-hot windows, CNN channels, rotations and reflections | Done |
| `models.py` | Baselines (constant, local ratio, logistic on one-hot & features), LightGBM, and a CNN; `loss` sets the training target  | Done |
| `ranking.py` | Position ids, position-grouped batches, expected-regret loss, ranker grades | Done |
| `metrics.py` | Log-loss, Brier, excess loss over the oracle, calibration, guess quality | Done |
| `plotting.py` | Shared figure style and colors for notebooks and the report | Done |
| `notebooks/01_exploration.ipynb` | Dataset exploration; saves figures to `results/figures/` | Done |
| `notebooks/02_modeling.ipynb` | Baselines and models; density, game-stage and policy shift (DAgger, weighting); saves tables to `results/tables/` | Done |
| `notebooks/03_figures.ipynb` | Figures for the presentation and report: model diagram, example boards, window size, calibration, self-play | Done |
| `notebooks/04_ranking.ipynb` | Training on the oracle's probabilities and ranking objectives: pilot, 8-seed results, self-play gap | In progress |
| `notebooks/InfMineSweeper.ipynb` | The final report: the three questions answered end to end, loading saved results by default | Done |
| `scripts/findings.py` | Recomputes every number in "Findings so far" | Done |
| `scripts/screenshot_density.py` | Computes and prints the density estimate | Done |
| `scripts/pilot_ranking.py` | Small CPU comparison of training targets | Done |
| `scripts/run_ranking.py` | Full-size retraining, test-set scores and self-play, with seed sweeps | Done |

## Setup

Requires Python 3.10+.

```bash
python3 -m venv .venv --prompt logic
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt   # exact versions used for the results
pip install -e .                  # the package itself
```

To install only part of it: `pip install -e .` gives the board, solver, oracle
and simulator; `pip install -e ".[models]"` adds LightGBM and the CNN;
`pip install -e ".[all]"` installs everything, notebooks and tests included.

`requirements.txt` pins the newest versions that still support Python 3.10.
PyTorch is used for the CNN. To train on an NVIDIA GPU, install the CUDA build
and check that it sees the GPU:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

On a machine without a GPU, the much smaller CPU-only build works too:

```bash
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
```

The CNN trains on the GPU when one is available; LightGBM runs on the CPU.

If ROS 2 is sourced in the shell, its pytest plugins break the venv's pytest.
Disable plugin auto-loading for this project:

```bash
echo 'export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1' >> .venv/bin/activate
```

## Usage

Play in the terminal (optional seed and mode as arguments):

```bash
python -m inf_minesweeper.board 42
python -m inf_minesweeper.board 42 hardcore
```

Commands: `r x y` reveal, `f x y` flag or unflag, `c x y` chord, `v x y` move
the view, `m` show mines, `h` help, `q` quit. x is the column, y is the row,
and y grows downward. After the first click, only cells that touch a revealed
cell can be played, as in the app.

Solve a board and get exact probabilities at the stuck position:

```python
from inf_minesweeper.board import Board, render_labeled, tenths
from inf_minesweeper.solver import Solver, sector_region, autoplay
from inf_minesweeper.oracle import frontier_proba

board = Board(seed=0)        # density defaults to the measured 0.21
solver = Solver(board, sector_region(board, radius=1, center=(4, 4)))
solver.reveal(4, 4)          # first click
solver.solve()               # every simple certain move

probs = frontier_proba(solver)   # {cell: P(mine)}
best = min(probs, key=probs.get) # safest guess
print(best, probs[best])

# Highlight cells without changing the game: one cell, or every candidate
# with its mine probability in tenths (0.14 shows as 1, 0.68 as 6).
print(render_labeled(board, 4, 4, view=14, marks=[best]))
print(render_labeled(board, 4, 4, view=14, marks=tenths(probs)))

print(autoplay(Board(seed=1)))           # full endless game, random guesses
```

Generate a dataset (a fixed number of games, or as many as fit in a time
budget; uses all CPU cores):

```bash
python -m inf_minesweeper.simulate --minutes 5 --out data/raw/guesses.npz
python -m inf_minesweeper.simulate --games 5000 --out data/raw/guesses.npz
```

Test sets for distribution shift use seeds that never appear in training
(the training data uses seeds 0 to 4,999) and, optionally, another density:

```bash
python -m inf_minesweeper.simulate --games 1000 --first-seed 100000 --density 0.20 --out data/raw/shift_p020.npz
python -m inf_minesweeper.simulate --games 1000 --first-seed 100000 --density 0.22 --out data/raw/shift_p022.npz
```

To play whole games with a trained model making the guesses, save the model
with pickle and pass it as the policy (`--epsilon 0` turns off random
guesses). The result is a normal dataset of the positions the model itself
reached, with its game scores:

```bash
python -m inf_minesweeper.simulate --games 1000 --first-seed 200000 --epsilon 0 \
    --policy results/pickles/lgb5.pkl --out data/raw/played/lgb5.npz
```

For a CNN, set `model.symmetrize = True` before pickling to make it average
over the 8 orientations when it plays. From Python,
`run(..., policy=model.predict)` does the same as `--policy`. Call it from a
notebook or from a script with an `if __name__ == "__main__":` guard, since
the worker processes are started fresh and re-import the calling script.

To retrain with another target and score the results on the test set and in
self-play (models and games are saved, so reruns skip what exists):

```bash
python scripts/run_ranking.py --smoke         # quick check: tiny models
python scripts/run_ranking.py --only cnn9_soft,cnn9_bce --seed 0,1,2
```

Results go to `results/tables/ranking.csv` and, averaged over seeds, 
`results/tables/ranking_seeds.csv`.

Load it:

```python
from inf_minesweeper.loader import load, split_by_game, crop

d = load("data/raw/guesses.npz")              # "../data/raw/..." from notebooks/
                                              # unscored=True keeps rows without a q
train, test = split_by_game(d["game"])        # whole games on each side
X = crop(d["window"], 5)                      # 5x5 windows from the stored 9x9
y, q = d["mine"], d["q"]                      # label and oracle probability
```

Print the summary of a saved dataset without replaying it, or compare
several (one row each):

```bash
python scripts/summarize.py data/raw/guesses.npz
python scripts/summarize.py data/raw/eval/*.npz --table
```

Run the tests (43 tests, about one minute):

```bash
pytest
```

Re-estimate the mine density from screenshots (needs Pillow):

```bash
python scripts/screenshot_density.py data/screenshots/*.png
```

Check that a copy of the code reproduces the reference board and solver:

```bash
python -c "
from inf_minesweeper.board import Board
from inf_minesweeper.solver import Solver, sector_region
b = Board(0, density=0.2)
print(sum(b.is_mine(x, y) for x in range(50) for y in range(50)))
S = Solver(b, sector_region(b, 1, (4, 4)))
S.reveal(4, 4); S.solve()
print(len(b.revealed), len(b.flagged), len(S.frontier()))"
```

Expected output: `544`, then `523 96 14`.

## How it works

**Board.** Mines are never stored. Whether a cell holds a mine is a seeded
hash of its coordinates compared with the density, so memory grows only with
the cells touched and any game replays exactly from its seed. The first-click
rule is configurable: `none`, `safe`, or `zero`. A cell shows one of 13 states
to the player: a number 0 to 8, hidden, flagged, mine hit, or wrong flag.

**Solver.** Sees only what a player sees. It applies two sound rules: a single
number whose remaining neighbors are all safe or all mines, and pairs of
overlapping numbers. It works inside a box of sectors, because on an infinite
board deduction almost never stalls everywhere at once. In a locked sector it
treats the mine that was hit as a known mine and marked wrong flags as known
safe cells, and it never plays there.

**Oracle.** Mines are independent and there is no global mine count, so
frontier cells that share no number are independent. Each connected piece is
solved exactly by enumerating the layouts consistent with the numbers,
weighted by density. Cells that touch the same numbers are merged into groups,
which keeps the search fast. Pieces that exceed a search budget return NaN.

## Terminology

A **forced guess** here is a position where no candidate cell is provably
safe, so some cell must be guessed to continue. The Minesweeper Wiki uses the
term more narrowly, for a region cut off from all further information, which
must be guessed no matter what else is solved. Many cells in this project's
forced-guess positions could still be resolved later by information from
elsewhere; the position as a whole cannot move without a guess.

Probabilities quoted on the wiki, such as two-thirds survival in a finned
box, assume a board with a fixed total number of mines. On an infinite board
with independent mines there is no total, so layouts with more mines are less
likely by a factor of p/(1 - p) each, and the same pattern can have different
odds.

## Missing data

Two kinds of values are missing, and in both cases whether a value is missing
depends on the value itself (missing not at random):

- **Hidden cells (features).** Every hidden cell has a true state the player
  cannot see. Mines are never revealed, revealed cells are safe by
  definition, and zeros open the area around them, so what is hidden carries
  information. Hidden cells are therefore not imputed: "hidden" is its own
  category in every encoding, and the models learn from the pattern of gaps.
- **Oracle probabilities (target).** When a position is too large for the
  oracle's search budget, its candidates get no exact probability. These rows
  are kept with `q = NaN` and their true mine label. `loader.load` leaves them
  out by default, because every oracle-based metric needs `q`; pass
  `unscored=True` to train on them too. They come from the largest, most
  tangled positions, so leaving them out under-represents the hardest
  guesses.

## Distribution shift

Training and test data come from the same simulator and settings, split by
whole games, so the fixed test set has no shift. Shift appears when a model
is used beyond that setting:

| Shift | Why it happens | How it is measured or handled |
| --- | --- | --- |
| Guessing policy | Training positions come from games guided mostly by the oracle; a model playing on its own reaches positions shaped by its own mistakes. | Play whole games with the model making the guesses (`--policy`) and score those games and the positions they reach; then retrain with those positions (DAgger, below). |
| Mine density | The app's density is measured at 0.209, with a 95% interval of 0.201 to 0.217. | Test sets simulated at 0.20 and 0.22 on unseen seeds, just outside that interval. |
| Simulator vs. app | The simulator simplifies the app (no reopening of locked sectors; its own start). | Density and independent mine placement are checked against app screenshots. |
| Game stage | Early positions differ from late ones. | Test results broken down by guess number within a game. |

In the terms of Dive into Deep Learning (reference 7), the policy shift is
mainly covariate shift: the windows a model sees change, while the game's
rules tie each position to its mine probabilities the same way. It is also a
feedback loop, since the model's own decisions produce the data it then
faces. The density shift is not purely covariate: a different density also
changes the mine probabilities that go with a given window.

The oracle gives the exact probability for any position, including shifted
ones, so a model's calibration and guess quality can be measured under every
one of these shifts, not just its accuracy against labels.

### Policy shift

1,000 games on unseen seeds (200,000 to 200,999) at density
0.21, with the guesser making every forced guess (`--epsilon 0`):

| Guesser | Cleared | Locked | Mines hit | Score | Mine chance of its guesses | Regret |
| --- | --- | --- | --- | --- | --- | --- |
| Random | 23.1 | 0.6 | 4.34 | 304 | 0.429 | 0.281 |
| LightGBM, 5×5 window | 23.8 | 0.4 | 3.54 | 316 | 0.267 | 0.114 |
| CNN, 9×9 window | 24.0 | 0.4 | 3.23 | 318 | 0.246 | 0.069 |
| CNN, 9×9 window, symmetrized | 24.0 | 0.4 | 3.22 | 318 | 0.240 | 0.060 |
| Oracle | 24.3 | 0.3 | 2.85 | 323 | 0.223 | 0 |

"Mine chance" is the oracle probability of the cells the guesser picked, and
regret is how much higher that is than the safest cell available.

On the same seeds, LightGBM's score of 316 captures 63% of the oracle's lead
over random guessing ((316 - 304) / (323 - 304)), and the 9×9 CNN's 318
captures 74%. These shares have a wide margin of error: on seeds 300,000 and
up (DAgger section below) the same two models capture 76% and 91%, and each
gain over random carries an interval of about ±4.5 points.

The policy shift is real, and affects both kinds of model. In their own games,
LightGBM's regret is 0.114 against 0.067 on the fixed test set, and the 9×9
CNN's (symmetrized) is 0.060 against 0.034. Missed safe cells
persist: a safe cell the guesser does not take stays on the frontier and is
passed over again at the next forced guess. The safest cell is the same cell
as at the previous forced guess in 13% of positions when the oracle plays
(ties), 56% when LightGBM 5&times;5 plays, and 62% when guessing at random. 
So per-guess regret in self-play counts one missed cell several times, and the 
game score is the cleaner summary.

### Retraining on the model's own games (DAgger)

The standard fix for this kind of shift is DAgger (Dataset Aggregation; Ross,
Gordon and Bagnell, reference 8). It comes from imitation learning, where a
model learns to copy an expert, and the same problem arises: once the model
acts on its own, its mistakes lead it into states the expert's data never
covered. DAgger runs the model, has the expert label the states it actually
visited, adds them to the training data, and retrains. Here the model's own
games supply the positions, and the true mines and the oracle supply the
labels. The full algorithm repeats this loop; below, one round is run for both
models with a control, then three rounds for each model.

To separate the effect of the right data from the effect of more
data, each model is also retrained with a control: the same amount of extra
data from games the oracle played on the same seeds.

| Retrained model | Extra training data |
| --- | --- |
| LightGBM 5×5, DAgger | `played/lgb5.npz`: 1,000 games LightGBM 5×5 played itself |
| LightGBM 5×5, control | `played/oracle.npz`: 1,000 games the oracle played |
| CNN 9×9, DAgger | `played/cnn9_sym.npz`: 1,000 games the symmetrized CNN played |
| CNN 9×9, control | `played/oracle.npz` |

The extra games are split 7/8 for fitting and 1/8 for early stopping, like
the original data. On the fixed test set, retraining does not hurt either
model:

| Model | Excess | Gap closed | ECE | Hit rate |
| --- | --- | --- | --- | --- |
| LightGBM 5×5 | 0.050 | 48% | 0.006 | 0.284 |
| LightGBM 5×5, DAgger | 0.049 | 49% | 0.003 | 0.284 |
| LightGBM 5×5, control | 0.049 | 49% | 0.007 | 0.283 |
| CNN 9×9, symmetrized | 0.029 | 70% | 0.019 | 0.251 |
| CNN 9×9, DAgger | 0.026 | 73% | 0.013 | 0.249 |
| CNN 9×9, control | 0.027 | 72% | 0.008 | 0.250 |

LightGBM barely moves with either kind of extra data, so it is limited by
what trees on one-hot cells can represent. The CNN improves with both (70% →
73% DAgger, 72% control), so it was still limited by data. On the test set the
DAgger–control difference is within the run-to-run variation of CNN training
(GPU randomness shifts a retrained CNN by a few tenths of a point).

The real test is self-play. All nine guessers played the same 1,000 new games
(seeds 300,000 to 300,999), with every forced guess made by the guesser:

| Guesser | Score | Gain over random (95% CI) | Share of oracle's lead | Locked | Mine chance of its guesses | Regret | Safest cell unchanged |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Random | 303.1 | | 0% | 0.62 | 0.428 | 0.278 | 62% |
| Logistic regression, 8 features | 315.7 | 12.6 ± 4.8 | 67% | 0.45 | 0.277 | 0.130 | 58% |
| LightGBM 5×5 | 317.5 | 14.4 ± 4.7 | 76% | 0.44 | 0.267 | 0.113 | 57% |
| LightGBM 5×5, DAgger | 316.1 | 13.0 ± 4.5 | 69% | 0.44 | 0.267 | 0.110 | 56% |
| LightGBM 5×5, control | 315.4 | 12.3 ± 4.3 | 65% | 0.48 | 0.265 | 0.111 | 56% |
| CNN 9×9, symmetrized | 320.3 | 17.2 ± 4.7 | 91% | 0.34 | 0.241 | 0.058 | 47% |
| CNN 9×9, DAgger | 319.9 | 16.8 ± 4.7 | 89% | 0.33 | 0.238 | 0.053 | 45% |
| CNN 9×9, control | 318.9 | 15.8 ± 4.6 | 83% | 0.36 | 0.240 | 0.057 | 47% |
| Oracle | 322.0 | 18.9 ± 4.4 | 100% | 0.29 | 0.224 | 0 | 13% |

"Gain over random" is the mean per-game score difference from random guessing
on the same seeds, with a 95% interval. "Safest cell unchanged" is the share
of forced guesses whose safest cell is the same cell as at the previous guess.

The models without retraining reproduce the earlier self-play run on seeds
200,000 and up almost exactly (regret 0.114 and 0.060 there), so the policy
shift is not a quirk of one set of games.

**One round of DAgger did not remove the shift.** For LightGBM, regret in its
own games fell by only 0.003 (0.113 → 0.110), no more than with the control
(0.111). For the CNN, DAgger did slightly better than its control (0.058 →
0.053, against 0.057), and the share of passed-over safe cells fell from 47%
to 45%. But every model still has a self-play regret about 1.6 to 1.7 times
its test-set regret, and scores moved by a point or two, well inside the ±4 to
5 point intervals. Two observations explain why:

- The model's guesses are not worse in its own games. Their mine chance there
  (0.267 for LightGBM, 0.240 for the CNN) is no higher than on the fixed test
  set (0.284 and 0.250). What grows is the gap to the best cell available,
  because a safe cell the model passes over stays on the frontier and is
  passed over again at later guesses. The higher regret is therefore mostly
  this feedback effect counting the same ranking errors several times, not
  the model meeting windows it cannot read.
- DAgger fixes errors caused by unfamiliar inputs. Here the errors are the
  model's ordinary ranking errors, which more examples of the same kind do not
  remove: LightGBM barely improved with any extra data, and the CNN improved
  with both kinds, its own games only slightly more than the oracle's.

**Several rounds close the gap only in proportion.** Full DAgger repeats the
loop: each round, the current model plays 1,000 games on fresh seeds (400,000
and up), those games are added to everything collected so far, and the model
is retrained. Over three rounds for each model, each round's model scored on
the fixed test set and in 1,000 self-play games on the same evaluation seeds
(300,000 to 300,999):

| Model | Round | Extra self-play games in training | Test-set regret | Self-play regret | Gap | Self-play ÷ test | Mine chance of its guesses | Score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LightGBM 5×5 | 0 (original) | 0 | 0.067 | 0.113 | 0.046 | 1.69 | 0.267 | 317.5 |
| LightGBM 5×5 | 1 | 1,000 | 0.066 | 0.111 | 0.044 | 1.68 | 0.266 | 315.0 |
| LightGBM 5×5 | 2 | 2,000 | 0.065 | 0.108 | 0.043 | 1.66 | 0.266 | 317.7 |
| LightGBM 5×5 | 3 | 3,000 | 0.064 | 0.107 | 0.043 | 1.67 | 0.265 | 316.5 |
| CNN 9×9 | 0 (original) | 0 | 0.034 | 0.058 | 0.024 | 1.71 | 0.241 | 320.3 |
| CNN 9×9 | 1 | 1,000 | 0.031 | 0.051 | 0.020 | 1.65 | 0.239 | 319.9 |
| CNN 9×9 | 2 | 2,000 | 0.031 | 0.050 | 0.018 | 1.61 | 0.239 | 319.3 |
| CNN 9×9 | 3 | 3,000 | 0.027 | 0.046 | 0.019 | 1.70 | 0.238 | 319.9 |

For LightGBM the gap shrinks from 0.046 to 0.043, about 7%, and stops
shrinking after round 2. For the CNN it shrinks more, from 0.024 to 0.018 to
0.019, about a fifth, which fits the CNN still being limited by data. But
test-set regret falls just as fast for both models, and the ratio of
self-play to test-set regret ends where it started, at about 1.7. Each round
makes the model better in general and its self-play regret follows; the extra
self-play data does not remove the repeated ranking errors behind the gap.
Scores move within noise. (These runs have no control, so they cannot separate
the self-play data's contribution from the data's size.)

**Weighting the missed positions does not help either.** If the gap comes
from repeated ranking errors, training could focus on them. All available
training games were pooled (the original fit games plus the three `played/`
sets, never the evaluation games), and every position where the original
model picked a cell worse than the safest by more than 0.1 got extra weight.
Weight 1 is the control, the same data unweighted. Each model's missed
positions are its own: 32% of the rows for LightGBM 5×5, 14% for the CNN
9×9, which ranks better. Every retrained model and its self-play games are
saved, so rerunning the notebook reproduces these numbers exactly.

| Model | Weight on missed positions | Test-set regret | Self-play regret | Gap | Score |
| --- | --- | --- | --- | --- | --- |
| LightGBM 5×5 | 1 (control) | 0.065 | 0.112 | 0.047 | 314.6 |
| LightGBM 5×5 | 3 | 0.066 | 0.112 | 0.046 | 315.5 |
| LightGBM 5×5 | 10 | 0.067 | 0.115 | 0.047 | 315.0 |
| CNN 9×9, symmetrized | 1 (control) | 0.036 | 0.057 | 0.022 | 319.9 |
| CNN 9×9, symmetrized | 3 | 0.035 | 0.058 | 0.022 | 319.6 |
| CNN 9×9, symmetrized | 10 | 0.037 | 0.063 | 0.026 | 319.6 |

Both models respond the same way. Weight 3 changes nothing, and weight 10
makes the model worse: LightGBM's test-set regret goes from 0.065 to 0.067
and its self-play regret from 0.112 to 0.115; the CNN's go from 0.036 to
0.037 and from 0.057 to 0.063, so its gap widens from 0.022 to 0.026.
Focusing on the hard positions costs accuracy elsewhere, most of all in the
model's own games, without fixing them. The scores differ by at most 1
point, well inside the ±4.7-point interval.

So neither model misses these positions for lack of emphasis in training.
Most likely it cannot rank them correctly from what it sees. For LightGBM
that could be its 5×5 window or the limits of trees on one-hot cells. The CNN
sees a 9×9 window and can combine cells, so its remaining misses most likely
depend on cells outside its window, which no reweighting can supply.

The self-play gap scales with the model's ordinary error: self-play regret
is about 1.6 to 1.7 times test-set regret for both models (0.112 against 
0.065 for LightGBM, 0.057 against 0.036 for the CNN). So the way to play
better in self-play is a model that ranks cells better in general, which is
where the CNN's larger window helps, rather than training on the model's own
positions or reweighting them. DAgger helps the CNN somewhat, but only as much
as it improves the model overall. The CNN passes over the safest cell less
often than LightGBM (47% against 57% of positions) and has half its regret.

### Training on the oracle's probabilities

If the gap comes from ordinary ranking errors, the fix is a model that ranks
better in general. The models above are all fitted to the true label `y`, a
single 0/1 draw with probability `q`. Fitting the oracle's probability `q`
itself aims at the same target, since the expected log-loss on `y` is lowest
when predicting `q`, but every row then carries the full answer instead of
one noisy sample of it.

The CNN 9×9 was retrained that way (`loss="soft"`) with nothing else changed:
the same fit, validation and test games, architecture and early stopping.
Eight seeds of each target were trained, the original model counting as seed
0 of `bce`, and every model played the same 1,000 self-play games (seeds
300,000 to 300,999):

| Target (8 seeds each) | Test-set regret | Self-play regret | Gap | Self-play ÷ test | Gap closed | ECE | Score |
| --- | --- | --- | --- | --- | --- | --- | --- |
| True label `y` (`bce`) | 0.032–0.037 | 0.055–0.062 | 0.024 | 1.66–1.73 | 71% | 0.005–0.019 | 319.7 |
| Oracle probability `q` (`soft`) | 0.016–0.017 | 0.029–0.031 | 0.013 | 1.73–1.86 | 84% | 0.003–0.006 | 320.7 |

Ranges are over the eight seeds; gap, gap closed and score are means.

**Fitting `q` halves the CNN's regret**, on the test set and in its own
games, and the two sets of seeds do not overlap on either measure. It also
closes more of the log-loss gap to the oracle (84% against 71%) and is better
calibrated. The gain is far larger than anything DAgger or reweighting
achieved, which fits the CNN being limited by noisy labels as much as by the
amount of data.

**The ratio does not fall.** Self-play regret halves because test-set regret
does: the ratio stays at about 1.7 to 1.8, if anything slightly higher than
with `bce`. This is the same pattern as DAgger and reweighting, with a much
larger step, and supports the conclusion above: the self-play gap scales with
the model's ordinary error, and the way to shrink it is a better model.

**The score difference is not detectable.** Paired with the original model
game by game, the eight `soft` models score between 1.4 points lower and 1.4
points higher, each with an interval of about ±3.3 points. The oracle itself
leads the original CNN by under 2 points, so 1,000 games cannot separate
models this close; regret measures the same improvement far more precisely.

Two ranking objectives were also tried, in a smaller pilot only: a listwise
term that scores the model's soft choice within each position, and
LightGBM's lambdarank. Neither improved on `soft`. Details are in
`notebooks/04_ranking.ipynb` and `results/ranking_pilot.md`.

### Density shift

The models from "Model results" below, scored unchanged on 1,000 games
simulated at densities 0.20 and 0.22 on unseen seeds (CNN rows symmetrized):

| Window | Density | Excess | Gap closed | ECE | Hit rate | Oracle hit rate |
| --- | --- | --- | --- | --- | --- | --- |
| 3×3 | 0.20 | 0.058 | 41% | 0.005 | 0.298 | 0.227 |
| 3×3 | 0.21 (test set) | 0.054 | 43% | 0.005 | 0.289 | 0.217 |
| 3×3 | 0.22 | 0.052 | 44% | 0.004 | 0.271 | 0.202 |
| 5×5 | 0.20 | 0.054 | 46% | 0.006 | 0.294 | 0.227 |
| 5×5 | 0.21 (test set) | 0.050 | 48% | 0.006 | 0.284 | 0.217 |
| 5×5 | 0.22 | 0.047 | 49% | 0.004 | 0.268 | 0.202 |
| 7×7 | 0.20 | 0.054 | 45% | 0.005 | 0.292 | 0.227 |
| 7×7 | 0.21 (test set) | 0.051 | 47% | 0.008 | 0.283 | 0.217 |
| 7×7 | 0.22 | 0.048 | 48% | 0.006 | 0.268 | 0.202 |

| CNN window | Density | Excess | Gap closed | ECE | Hit rate | Oracle hit rate |
| --- | --- | --- | --- | --- | --- | --- |
| 3×3 | 0.20 | 0.069 | 31% | 0.004 | 0.317 | 0.227 |
| 3×3 | 0.21 (test set) | 0.065 | 32% | 0.005 | 0.314 | 0.217 |
| 3×3 | 0.22 | 0.064 | 31% | 0.003 | 0.298 | 0.202 |
| 5×5 | 0.20 | 0.041 | 58% | 0.009 | 0.277 | 0.227 |
| 5×5 | 0.21 (test set) | 0.039 | 60% | 0.004 | 0.268 | 0.217 |
| 5×5 | 0.22 | 0.037 | 60% | 0.004 | 0.254 | 0.202 |
| 7×7 | 0.20 | 0.035 | 65% | 0.017 | 0.266 | 0.227 |
| 7×7 | 0.21 (test set) | 0.032 | 66% | 0.015 | 0.258 | 0.217 |
| 7×7 | 0.22 | 0.030 | 67% | 0.013 | 0.244 | 0.202 |
| 9×9 | 0.20 | 0.031 | 69% | 0.016 | 0.258 | 0.227 |
| 9×9 | 0.21 (test set) | 0.029 | 70% | 0.019 | 0.251 | 0.217 |
| 9×9 | 0.22 | 0.027 | 71% | 0.014 | 0.237 | 0.202 |

The models hold up across the density uncertainty, and 0.20 and 0.22 lie
just outside the measured interval, so this is a slightly conservative test:
excess changes by at most
0.004 for every model, LightGBM calibration stays under 0.01 and CNN
calibration under 0.02, even though positions at 0.22 have
nearly twice as many candidates as at 0.20. No retraining on mixed densities
is needed.

### Game-stage shift

The fixed test set broken down by the guess's number within its game:

| Model | Guess | Rows | Excess | Regret | Hit rate |
| --- | --- | --- | --- | --- | --- |
| LightGBM 5×5 | 1st | 49,503 | 0.056 | 0.070 | 0.163 |
| LightGBM 5×5 | 2nd–3rd | 86,166 | 0.052 | 0.072 | 0.206 |
| LightGBM 5×5 | 4th–6th | 98,795 | 0.050 | 0.070 | 0.259 |
| LightGBM 5×5 | 7th–11th | 97,198 | 0.048 | 0.068 | 0.309 |
| LightGBM 5×5 | 12th+ | 70,305 | 0.046 | 0.060 | 0.362 |
| CNN 9×9 | 1st | 49,503 | 0.031 | 0.035 | 0.129 |
| CNN 9×9 | 2nd–3rd | 86,166 | 0.029 | 0.035 | 0.168 |
| CNN 9×9 | 4th–6th | 98,795 | 0.028 | 0.034 | 0.223 |
| CNN 9×9 | 7th–11th | 97,198 | 0.028 | 0.033 | 0.274 |
| CNN 9×9 | 12th+ | 70,305 | 0.028 | 0.033 | 0.335 |

Neither model gets worse later in a game: excess and regret stay flat or
fall slightly. The hit rate roughly doubles from the first guess to the
twelfth and later, but with regret flat that comes from the positions, not
the models: late in a game, even the safest cell available is riskier.

## Mine density in the app

Estimated from eight screenshots of cleared sectors with the app's sector
lines turned on, in both the light and the dark theme. In a cleared sector
every hidden cell is a flagged mine; `inf_minesweeper.screenshots` locates
the sector lines and classifies each cell. Sectors containing anything else,
such as unfinished cells or icons, are dropped, and a sector that appears in
more than one screenshot is counted once.

- 148 distinct cleared sectors, 1,982 mines in 9,472 cells: density 0.209,
  with a 95% interval of 0.201 to 0.217. The simulator uses 0.21.
- Mines per sector range from 6 to 22, with mean 13.4 and variance 10.4. A
  binomial count at this density has variance 10.6, so the data fit
  independent placement and rule out a fixed number of mines per sector.
- Selection bias is small. Only cleared sectors are counted, and dense
  sectors are more likely to end up locked. In simulation at a true density
  of 0.21, locked sectors average 0.25 and cleared sectors 0.2076, against
  0.2085 for all sectors: a bias of about -0.001 when 2 to 3% of sectors are
  locked, growing to roughly -0.005 if 10% are. The first is well inside the
  sampling error of the estimate (0.004); the second is about the same size,
  so 0.21 stands either way.

## The dataset

`simulate.py` plays endless games in a 7×7 block of sectors and scores the
inner 5×5, because sectors on the edge of the play box cannot always be
finished. In each game the solver plays its certain moves, then the oracle
flags and reveals every cell it can prove. When nothing certain is left, the
position is a forced guess and every candidate cell becomes one row: its 9×9
window of visible states, its oracle probability, and whether it is a mine.
The guess itself is the oracle's safest cell, or a random candidate 10% of
the time (`epsilon = 0.1`), so the data also contains positions the oracle
would not have reached.

The current dataset comes from 5,000 games, seeds 0 to 4,999
(`python -m inf_minesweeper.simulate --games 5000`, about 7.5 minutes):

- 62,701 forced-guess positions and 2,063,361 rows: about 33 candidates per
  position and 12.6 guesses per game. The file is 11.0 MB.
- Mean oracle probability 0.4220, actual mine rate 0.4228.
- Log-loss on these rows: 0.587 for the oracle, 0.681 for a constant equal to
  the mine rate, 0.796 for a constant equal to the density. Learned models
  should land between the first two; the gap of about 0.094 is what they can
  win.
- Per game, 24.2 of 25 inner sectors cleared, 0.3 locked, mean score 320.
  Mines hit average 3.1 per game, most of them in the outer ring of the play
  box, which is not scored.
- 72,031 candidate cells (3.4%) were dropped because their component exceeded
  the oracle's search budget of 200,000 nodes. This dataset predates keeping
  those rows (see "Missing data"), so they are absent from it; datasets
  generated since, such as the shift and self-play sets, keep them.
- Cleared sectors have density 0.2082 and locked sectors 0.2569, against a
  true 0.21: the selection bias described above, measured on this data.
- A few percent of games end early: the first guess locks the starting sector
  before the opening reaches its edge, leaving nothing playable. These games
  are kept as they are, since locked sectors never reopen here.
- Splitting by game with a 20% test share gives 4,000 training games and
  1,000 test games.

## Model results

LightGBM, the CNN and the L1 logistic regression are trained on 3,500 games 
of the 5,000-game dataset, with 500 games for early stopping or choosing C; 
the other baselines, which need neither, use all 4,000 training games. 
Everything is tested on the 1,000 held-out games. "Excess" is the expected
log-loss above the oracle's, so 0 is perfect. "Gap closed" is measured from
the mine-rate constant to the oracle. "ECE" is calibration error. "Hit rate"
is the oracle probability of the cell each model would guess, so it is the
chance of hitting a mine; the oracle's own is 0.217 and a random pick's
0.447. "Regret" is how much higher that is than the oracle's pick.

### Handcrafted features

Eight summary features of the candidate's 3×3 neighborhood: the reasoning a
player does at a glance. Four of them use a **local ratio**, the estimate a
player makes from one touching number at a time:

$$ \text{Local Ratio} \equiv \Phi(c) = \frac{n - N_m}{N_h} $$

where $c$ is the candidate cell, $n$ is the revealed number, $N_{m}$ is the 
number of flags or exploded mines touching that cell, and $N_{h}$ is the number 
of hidden cells touching it. For example, a 2 with one flag and three hidden cells 
around it says 1 ÷ 3 ≈ 0.33 for each of those cells.

| Feature | What it measures | Why it can help |
| --- | --- | --- |
| `n_numbers` | How many of the 8 neighbors are revealed numbers | More touching numbers means more constraints on the cell |
| `n_unknown` | How many neighbors are still hidden | A cell surrounded by hidden cells sits in unexplored territory, closer to the base density |
| `n_known_mines` | How many neighbors are flagged or exploded mines | Mines the surrounding numbers have already used up |
| `sum_numbers` | The total of the touching numbers | A rough signal of how mine-heavy the area is |
| `ratio_mean` | The local ratio averaged over the touching numbers | A beginner's overall estimate |
| `ratio_max` | The most pessimistic touching number | One number saying "every hidden cell around me is a mine" decides the cell; LightGBM's first split uses this feature |
| `ratio_min` | The most optimistic touching number | Catches cells one neighbor makes look nearly safe |
| `ratio_union` | $1 − \prod (1 − R)$: the chance at least one number says "mine", if the numbers were independent | Combines all the touching numbers into one probability |

Each ratio reads one number at a time and ignores how the numbers overlap,
which is exactly what the oracle accounts for and what the window models
learn on top of these features. In the results below, the logistic
regression uses these 8 features alone; LightGBM gets them alongside the
one-hot window.

### Results

| Model | Log-loss | Excess | Gap closed | ECE | Hit rate | Regret |
| --- | --- | --- | --- | --- | --- | --- |
| Constant, board density 0.21 | 0.793 | 0.209 | | 0.211 | 0.447 | 0.230 |
| Constant, training mine rate | 0.681 | 0.096 | 0% | 0.003 | 0.447 | 0.230 |
| Local ratio (no fitting) | 0.654 | 0.069 | 28% | 0.013 | 0.319 | 0.102 |
| L1 logistic regression, 9×9 one-hot | 0.653 | 0.069 | 28% | 0.022 | 0.316 | 0.098 |
| Logistic regression, 8 features | 0.644 | 0.061 | 36% | 0.010 | 0.305 | 0.088 |
| LightGBM, 3×3 window | 0.638 | 0.054 | 43% | 0.005 | 0.289 | 0.071 |
| LightGBM, 5×5 window | 0.634 | 0.050 | 48% | 0.006 | 0.284 | 0.067 |
| LightGBM, 7×7 window | 0.635 | 0.051 | 47% | 0.008 | 0.283 | 0.066 |
| CNN, 3×3 window | 0.650 | 0.065 | 32% | 0.005 | 0.314 | 0.097 |
| CNN, 5×5 window | 0.622 | 0.039 | 60% | 0.004 | 0.268 | 0.051 |
| CNN, 7×7 window | 0.615 | 0.032 | 66% | 0.015 | 0.258 | 0.041 |
| CNN, 9×9 window | 0.612 | 0.029 | 70% | 0.019 | 0.251 | 0.034 |

- LightGBM closes about half the gap to the oracle and is well calibrated
  (ECE under 0.01). Early stopping kept 149, 368 and 264 trees for the 3×3,
  5×5 and 7×7 windows; each trained in under a minute.
- Going from 3×3 to 5×5 helps; 7×7 adds nothing for the trees. Either the
  information beyond two cells away is small, or trees on one-hot cells cannot
  use it. The CNN tests which.

The CNN rows use `predict(..., symmetrize=True)`, which averages over the 8
rotations and reflections and lowers excess by up to 0.006 (most for the
larger windows). Without it, excess is 0.066, 0.041, 0.038 and 0.034 for
windows 3×3 to 9×9.

- The CNN keeps improving with the window, unlike LightGBM: excess falls from
  0.039 at 5×5 to 0.029 at 9×9, and the 9×9 model closes 70% of the gap to the
  oracle, with diminishing returns past 7×7. So there is useful information
  beyond two cells away, which trees on one-hot cells could not use.
- At 3×3 the CNN is worse than LightGBM, which also gets the 8 handcrafted
  features. From 5×5 on, the CNN is ahead.
- The 9×9 model is among the least calibrated (ECE 0.019), though its rankings, and
  so its guesses, are the best: its picks hit a mine 25.1% of the time,
  against 21.7% for the oracle.
- `models.ConvNeuralNet(layers=L)` sees exactly a (2L + 1)×(2L + 1) window: its 3×3
  convolutions have no padding, so each layer trims one cell from every side
  until only the candidate is left. Early stopping chose epochs 10, 6, 5 and
  3 for 3×3 to 9×9.

The proposal planned an L1-regularized logistic regression on the one-hot window, 
as an interpretable linear baseline. On the full 9×9 window (1,040 yes/no columns, 
C chosen on the validation games) it closes 28% of the gap, about the same as the 
local-ratio rule with no fitting and well below the logistic regression on 8 
handcrafted features (36%). The penalty does not find a small set of cells that 
matter: the chosen model keeps 504 of its 1,040 weights. A linear model can only add 
up evidence from each cell separately, while a mine's probability depends on how the 
numbers around a cell combine. LightGBM and the CNN can learn those combinations, 
and they close 48% and 70% of the gap.

### Hyperparameters and model size

Only the window size and the L1 penalty strength C were varied on purpose. Early 
stopping on the 500 validation games chose the number of trees (patience 100 
rounds) and of epochs (patience 3); every other setting was fixed at a common default 
and not tuned, so the learned models' results are, if anything, conservative.

| Model | Fixed settings | Size |
| --- | --- | --- |
| L1 logistic regression | 9×9 one-hot window, L1 penalty, `saga` solver; C = 0.01 chosen on validation from 0.001, 0.01, 0.1, 1 | 504 of 1,040 weights nonzero |
| Logistic regression | 8 standardized features, L2 penalty, C = 1.0 | 9 parameters |
| LightGBM | learning rate 0.05, 63 leaves per tree, at least 100 rows per leaf, 80% row and 50% column subsampling | 149 / 368 / 264 trees for 3×3 / 5×5 / 7×7, every tree using all 63 leaves (5×5: 23,184 leaves, 22,816 splits) |
| CNN | 64 channels per layer, batch 2,048, Adam with learning rate 0.002 and weight decay 1e-4, learning rate ×0.3 when validation loss stalls, random rotations and reflections | 11,905 / 48,961 / 86,017 / 123,073 weights for 3×3 / 5×5 / 7×7 / 9×9 |

The 9×9 CNN's 123,073 weights are trained on about 1.4 million rows (the
3,500 fitting games), roughly 12 rows per weight. LightGBM's inputs are the
one-hot window: every cell except the candidate becomes 13 yes/no columns, one
per state (24 × 13 = 312 columns for 5×5), plus the 8 handcrafted features.

## Findings so far

Generated by `scripts/findings.py` (1,000 games per policy and density, seeds 0 to 999).

- An unbounded solver does not stop: runs were still going past 100,000
  revealed cells. Games are therefore played in a 7×7 block of sectors and
  scored on the inner 5×5.
- Guess quality shows up in the score. Over 1,000 endless games at density
  0.21, with every certain move played and only the forced guesses
  differing, random guessing clears a mean of 23.0 of 25 sectors,
  locks 0.62, and scores 302; always taking the oracle's safest
  cell clears 24.2, locks 0.31, and scores 321. The paired
  difference is 18.8 ± 4.7 points per game (95%). The gap between the
  two policies is what the learned models compete for.
- The oracle's lead holds across the uncertainty in the measured density.
  Scores rise with density because a cleared sector earns one point per
  mine.

  | Density | Policy | Cleared | Locked | Score |
  | --- | --- | --- | --- | --- |
  | 0.20 | random | 23.3 | 0.35 | 294 |
  | 0.20 | oracle | 24.5 | 0.19 | 310 |
  | 0.21 | random | 23.0 | 0.62 | 302 |
  | 0.21 | oracle | 24.2 | 0.31 | 321 |
  | 0.22 | random | 22.2 | 1.06 | 302 |
  | 0.22 | oracle | 24.1 | 0.43 | 333 |

- The oracle is calibrated against the true mines. Over 2,063,361 candidate
  cells, the mean predicted probability is 0.422 and the actual mine rate
  is 0.423; across 20 probability bins the largest gap is 0.011.
- The solver's two rules are incomplete. In 15% of the 7,323 positions
  where the solver is stuck, the oracle still finds a cell that is
  certainly safe. A forced guess is therefore defined by the oracle (no
  certain-safe cell left), not by the solver stalling.
- The oracle takes a median of 15 ms per stuck position (95th
  percentile 219 ms); 2.7% of candidate cells exceed its search
  budget of 200,000 nodes and are left out of the data.

## Layout

```
src/inf_minesweeper/   package code
tests/                 pytest tests (*_test.py)
notebooks/             exploration, modeling and figure notebooks, and the final report
scripts/               one-off analysis scripts
data/screenshots/      app screenshots used for the density estimate
data/                  simulated datasets (not tracked; download from the v1.0 release, see DATA.md)
results/               results tables as CSV & report figures as final_*.png (tracked); saved models (not tracked, see DATA.md)
```

## Later ideas

Outside the scope of this project:

- **DAgger with a control over several rounds:** the multi-round runs have no
  control, so they cannot separate the self-play data's effect from more data.
  Running the same rounds with oracle-played games would settle it.
- **Larger CNN windows:** the CNN kept improving up to 9×9, with diminishing returns.
  Trying 11×11 or 13×13 would test whether its remaining misses depend on cells
  further out. The dataset stores 9×9 windows, so this means regenerating the data
  with larger windows.
- **Timed mode:** clear as many sectors as possible before the clock runs out.
  This turns guessing into a speed trade-off, since a slow exact answer can
  score worse than a fast approximate one.
- **First-click initialization:** how the first-click rule biases mine density
  near the start, and whether models lose calibration there.
- **True endless gameplay:** circle back to locked sectors by clearing neighboring
  sectors. Requires major changes to the scoring system.
- **Playable front end with a model-assist overlay:** a GUI over `board.py` that
  shows the model's mine probabilities on the frontier, or lets the model
  play while you watch. infinisweeper (reference 6) is a working example of
  an infinite-scrolling board in Pygame Zero.
- **Game themes:** customize the colorway for the numbers, markers, etc. Let the
  models have a little fun of their own.

## License

The [code](https://zenodo.org/records/25078477) is released under the Apache 
License 2.0; see `LICENSE`. The
[datasets and trained models](https://zenodo.org/records/25077142) in the 
v1.0 release are under CC BY 4.0; see `DATA.md`. The app screenshots in 
`data/screenshots/` are from Infinite Minesweeper and are included only as 
data for the density estimate; they are not covered by either license.

## References

1. Infinite Minesweeper (iOS game), App Store page:
   https://apps.apple.com/app/id6476042029
   The game this project models: sector scoring, the first-click rule, and the
   mine density used by the simulator.
2. Seeded, "Minesweeper Cheats on Your First Click" (YouTube Short):
   https://www.youtube.com/shorts/RcypVbPEprE
   How Minesweeper adjusts the board on the first click; background for the
   `first_click` option.
3. Minesweeper Wiki, "Forced Guess":
   https://minesweeper.wiki.gg/wiki/Forced_Guess
   Definitions and examples of forced guesses (50/50, pseudo 50/50, finned
   box). Note that this project uses "forced guess" more broadly; see
   "Terminology" above.
4. Minesweeper Wiki, Guessing category:
   https://minesweeper.wiki.gg/wiki/Category:Guessing
   Pages on guessing, 50/50s, and pseudo 50/50s.
5. Minesweeper Wiki, Patterns category:
   https://minesweeper.wiki.gg/wiki/Category:Patterns
   Easy, medium, and evil deduction patterns; background for what the
   solver's two rules can and cannot catch.
6. lordmauve, infinisweeper (GPL-3.0):
   https://github.com/lordmauve/infinisweeper
   An infinite-scrolling Minesweeper in Python and Pygame Zero; reference for
   a playable front end. Its code is GPL-3.0, so a front end that copies it
   must also be released under GPL-3.0.
7. A. Zhang, Z. C. Lipton, M. Li and A. J. Smola, *Dive into Deep Learning*,
   section 4.7, "Environment and Distribution Shift":
   https://d2l.ai/chapter_linear-classification/environment-and-distribution-shift.html
   Types of distribution shift (covariate, label, concept), corrections by
   reweighting, and feedback loops where a model's decisions change its data.
8. S. Ross, G. J. Gordon and J. A. Bagnell, "A Reduction of Imitation Learning
   and Structured Prediction to No-Regret Online Learning," *Proceedings of the
   14th International Conference on Artificial Intelligence and Statistics
   (AISTATS)*, arXiv 1011.0686 [cs.LG], 2011:
   https://arxiv.org/abs/1011.0686
   Introduces DAgger, the retraining-on-your-own-mistakes method used in
   "Retraining on the model's own games (DAgger)".

<!-- Add further references below: papers, videos, solver write-ups. -->