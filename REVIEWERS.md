# Supplementary material

Anonymised supplement for *A pre-registered negative result for latent world models in protein
design, and what current benchmarks cannot show*. Start with `README.md`, which documents the
repository layout, the five experiment scripts behind the 21 registered predictions, and the
exact commands that produced every committed result file.

## What is here

Everything needed to inspect the analysis and re-derive every number in the paper from the
committed result files:

- `biodreamer/` — the library (encoder, dynamics and reward heads, baselines, evaluation).
- `scripts/` — the five experiment scripts, the scorer, and the figure and table generators.
- `results/` — the result shards the paper reports, plus the scored markdown reports.
- `tests/` — 336 tests, including the leakage-firewall and budget-accounting checks.
- `splits/` — the held-out registry enforced by the firewall.
- `plan.yaml`, `PREREGISTRATION.md` — the registration record: thresholds, predictions, and the
  reading attached to each possible outcome, with dated amendments.
- `paper/mlbio2027/` — the manuscript source and the three figures.

## Verifying without re-running anything

Every number in the paper is scored from the committed shards in `results/`. With the package
installed (`pip install -e .`), this re-derives all 21 prediction outcomes in under a minute and
needs no input data and no GPU:

    python scripts/wm_phase13_report.py

`python scripts/paper_figures.py` and `python scripts/paper_appendix_tables.py` likewise
regenerate the figures and the appendix tables from those same files.

## What is deliberately not here

- **The input corpora.** The two datasets total roughly 1 GB and are public; `README.md` gives
  the download locations and the expected paths. They are needed only to re-run experiments
  from scratch, not to check any number in the paper.
- **The version-control history.** The paper's pre-registration claim rests on commit order:
  each threshold and each reading of a possible outcome was committed before any result file for
  that experiment existed. Commit metadata identifies the authors, so the history is omitted from
  this anonymised supplement. The repository will be linked at camera-ready, where that ordering
  can be checked directly. `PREREGISTRATION.md` records the same registration dates and
  amendments in anonymised form.
- **Trained model weights.** Every experiment trains from scratch under a fixed seed; the
  scripts regenerate the models they evaluate.

The copyright line in `LICENSE` and the author field in the manuscript are anonymised for review.
