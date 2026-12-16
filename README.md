# Latent world models for protein design

Code, data, results and manuscript for a pre-registered evaluation of latent world models as
representation learners for protein fitness prediction.

**The headline result is negative.** Across 21 predictions registered before the corresponding
runs, no world-model configuration beat a one-hot additive ridge baseline on any comparison
registered in advance. Thirteen predictions held and eight did not; the failures are reported
alongside the successes, and one prediction held only vacuously and is marked as such.

The pre-registration claim rests on commit order: each threshold and each reading of a possible
outcome was committed before any result file for that experiment existed.

## Layout

| path | what it is |
|---|---|
| `PREREGISTRATION.md` | the registered predictions, thresholds and failure readings. An **input**: parsed by `scripts/paper_pred_table.py` |
| `plan.yaml` | machine-readable plan the registration is checked against |
| `scripts/` | the 28 scripts that produce and report every number in the paper |
| `biodreamer/` | library: Potts landscapes, evaluation harness, leakage firewall, run tracking |
| `results/` | every committed result file the paper draws on, plus per-shard logs |
| `results/stale_shards_2026-12-03/` | the 8 quarantined shards behind defect 6 of the defect log |
| `splits/heldout.yaml` | the leakage-firewall registry: which assays may never be trained on |
| `paper/mlbio2027/` | manuscript source, bibliography, official TMLR style files, figures |
| `tests/` | 336 unit tests covering the library and the experiment harnesses |
| `data/` | input corpora (gitignored, see below) |

## Setup

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.lock.txt
.venv/bin/pip install -e . --no-deps
```

`requirements.lock.txt` pins the exact versions named in the paper's reproducibility appendix.

### Data

Two corpora are read from disk and are not distributed here:

| path | what | needed by |
|---|---|---|
| `data/raw/proteingym/extracted/DMS_ProteinGym_substitutions/` | the 217 ProteinGym substitution assays (~1 GB) | E1 on HIS3, the crossover and composition measurements |
| `data/raw/ssmula/extracted/data/` | the SSMuLA four-site landscapes (~65 MB) | the campaign-join tests |

Obtain the ProteinGym substitution release from [proteingym.org](https://proteingym.org) and unpack
it at the path above. Tests that need a corpus skip cleanly when it is absent, so the suite runs on
a bare checkout.

## Verifying without re-running anything

Scoring is separate from training, so every registered prediction can be re-scored from the
committed shards in seconds:

```bash
.venv/bin/python -I scripts/wm_phase13_report.py
```

This merges the shards, applies the registered thresholds as constants, prints `PASS`/`FAIL` for
all 21 predictions, and rewrites `results/wm_*.md`. It states no threshold of its own: the numbers
come from the shards and the thresholds from the pre-registration.

Regenerate the paper's artifacts and rebuild it:

```bash
.venv/bin/python -m pytest tests -q               # 336 passed, 7 skipped
.venv/bin/python scripts/paper_appendix_tables.py # -> paper/mlbio2027/appendix_tables.tex
.venv/bin/python scripts/paper_figures.py         # -> paper/mlbio2027/figures/*.pdf

cd paper/mlbio2027 && pdflatex paper && bibtex paper && pdflatex paper && pdflatex paper
```

Every table and figure in the paper is generated from committed result files. Regenerate them
rather than editing them in place; the generators fail loudly on drift.

## The experiments

The 21 predictions come from five experiments. Each is one script, run once per seed, writing one
shard per seed; `scripts/wm_phase13_report.py` scores all of them.

| experiment | question | predictions | script | shards |
|---|---|---|---|---|
| **E1** | Does a mutation-conditioned latent model generalise to **unseen mutation orders**? Train on 1–2 mutation variants, rank held-out variants with 3 or more. | E1.1–E1.5 | `wm_order.py` | `wm_order_his3_s[0-4]`, `wm_order_his3st_s[0-4]`, `wm_order_potts_s[0-4]` |
| **E2** | Can any arm find **reciprocal sign epistasis** — pairs where each single mutation is deleterious but the double is beneficial? An additive model cannot represent this, which makes it the friendliest available test. | E2.1–E2.7 | `wm_rse.py` | `wm_rse_s[0-4]`, `wm_rse_big_s[0-4]`, `wm_rse_loc_s[0-4]` |
| **E3** | Which **anti-collapse mechanism** earns its cost, judged on prediction and rollout rather than on effective rank? | E3.1–E3.3 | `wm_anticollapse.py` | `wm_anticollapse_s[0-4]` |
| **E4** | Does **rollout fidelity decay with sequence length**, holding generative process, budget and optimiser fixed? | E4.1–E4.3 | `wm_length.py` | `wm_length_s[0-2]` |
| **E5** | Is the inverse-dynamics head's cost carried by its **gradient into the encoder**? Detach both ends and see whether precision recovers. | E5.1–E5.3 | `wm_detach.py` | `wm_detach_s[0-4]` |

### What each prediction asks

**E1 — order generalisation.** `E1.1` no arm beats additive+count by more than 0.019 Spearman on
held-out order ≥ 3, in a majority of five seeds (*held: 0/5*). `E1.2` composed latent transitions
degrade monotonically with mutation order (*failed: non-monotonic*). `E1.3` the per-position
dynamics head is no worse than the broadcast head (*failed: 0.349 vs 0.393*). `E1.4` the negative
survives equal optimiser steps rather than equal epochs (*held: 0/5 at 6,400 steps*). `E1.5` more
steps improve the reward-only arm in absolute terms (*failed: 0.252 at 6,400 against 0.352 at
2,800 — the arms are data-limited, not compute-limited*).

**E2 — reciprocal sign epistasis.** `E2.1` the metric is readable, every arm beats chance (*held*).
`E2.2` no arm beats the additive baseline by more than 0.05 recall in a majority of five seeds
(*held: 0/5*). `E2.3` the inverse-dynamics head does not help (*held: 0.041 against 0.078*).
`E2.4` the negative survives a matched 4,000-read budget (*failed: exceeded in 5/5*). `E2.5` more
data improves absolute performance (*failed: 0.071 at 4,000 reads against 0.078 at 608*). `E2.6`
the collapse behind E2.4 is distributional rather than volumetric (*held: additive recall 0.211 on
local reads against 0.030 on uniform reads*). `E2.7` at matched budget **and** distribution the
negative holds (*held: 0/5*). Together E2.6–E2.7 show that E2.4's apparent win came from the
baseline collapsing on far-from-wild-type data, not from the model improving.

**E3 — anti-collapse.** `E3.1` the unprotected arm collapses (*failed: effective-rank ratio 0.598
against a threshold of 0.5*). `E3.2` stop-gradient alone suffices for rollout (*held: 0.971, the
best arm*). `E3.3` no mechanism improves precision@100 in a majority of ten cells (*failed
narrowly: `sg+sigreg` won 7/10 at +0.014, p = 0.344*).

**E4 — sequence length.** `E4.1` nine-step rollout accuracy falls monotonically with length under a
fixed budget (*failed, in the opposite direction: 0.63 → 0.73 → 0.83 → 0.91 as length grows from 32
to 256*). `E4.2` the fall is smaller when reads-per-site is held constant (*held **vacuously** — no
fall occurred under either arm, so the comparison has nothing to explain and is not banked as
evidence*). `E4.3` one-step prediction stays accurate at every length (*held: worst case 0.945*).

**E5 — gradient attribution.** `E5.1` precision recovers when the inverse head's gradient is cut
(*held: the difference is exactly +0.0000 in all ten cells*). `E5.2` the head still learns its own
task with both ends detached (*held: 0.933 position accuracy against chance 0.031*). `E5.3` the
pooled variant recovers too (*held: also exactly +0.0000*). A head that learns its task perfectly
still damages the model purely by reshaping the representation on its way; remove that influence
and the damage disappears to the last digit.

### Re-running an experiment

All five scripts take the same environment knobs. `BD_TAG` names the output shard — **set it to
something new when experimenting, or a committed shard will be overwritten.**

| variable | meaning |
|---|---|
| `BD_TAG` | suffix for the output file, e.g. `_s0` → `results/wm_order_s0.json` |
| `BD_SEED_LIST` | comma-separated seeds (default `0,1,2,3,4`) |
| `BD_DIMS` | latent widths (default `64,128`) |
| `BD_EPOCHS` | training epochs per arm (default `400`) |
| `BD_ARMS` | restrict the run to a subset of arms |
| `BD_DEVICE` | `cpu` to force CPU; the default is CUDA when available |

The commands that produced the committed shards:

```bash
# E1.1-E1.3, and the Potts control
for s in 0 1 2 3 4; do
  BD_LANDSCAPE=his3  BD_TAG=_his3_s$s  BD_SEED_LIST=$s .venv/bin/python -I scripts/wm_order.py
  BD_LANDSCAPE=potts BD_TAG=_potts_s$s BD_SEED_LIST=$s .venv/bin/python -I scripts/wm_order.py
done

# E1.4-E1.5: optimiser steps held constant instead of epochs, d=128 only
for s in 0 1 2 3 4; do
  BD_LANDSCAPE=his3 BD_STEPS=6400 BD_DIMS=128 BD_TAG=_his3st_s$s BD_SEED_LIST=$s \
    .venv/bin/python -I scripts/wm_order.py
done

# E2.1-E2.3 singles only; E2.4-E2.5 plus 3,392 uniform reads; E2.6-E2.7 plus 3,392 local reads
for s in 0 1 2 3 4; do
  BD_TAG=_s$s     BD_SEED_LIST=$s                                  .venv/bin/python -I scripts/wm_rse.py
  BD_TAG=_big_s$s BD_SEED_LIST=$s BD_RSE_EXTRA=3392                .venv/bin/python -I scripts/wm_rse.py
  BD_TAG=_loc_s$s BD_SEED_LIST=$s BD_RSE_EXTRA=3392 BD_RSE_LOCAL=5 .venv/bin/python -I scripts/wm_rse.py
done

# E3, E4, E5
for s in 0 1 2 3 4; do BD_TAG=_s$s BD_SEED_LIST=$s .venv/bin/python -I scripts/wm_anticollapse.py; done
for s in 0 1 2;     do BD_TAG=_s$s BD_SEED_LIST=$s .venv/bin/python -I scripts/wm_length.py;       done
for s in 0 1 2 3 4; do BD_TAG=_s$s BD_SEED_LIST=$s .venv/bin/python -I scripts/wm_detach.py;       done
```

### Checking the pipeline cheaply

A full sweep is an overnight job on a single GPU. To confirm the code path runs end to end, use a
tiny epoch count, one seed, one width and a throwaway tag. Each of these finishes in a few minutes:

```bash
BD_LANDSCAPE=his3 BD_TAG=_smoke BD_SEED_LIST=0 BD_DIMS=64 BD_EPOCHS=5 .venv/bin/python -I scripts/wm_order.py
BD_TAG=_smoke BD_SEED_LIST=0 BD_DIMS=64 BD_EPOCHS=5 BD_NDOUBLE_TEST=2000 BD_NRSE_SET=4000 .venv/bin/python -I scripts/wm_rse.py
BD_TAG=_smoke BD_SEED_LIST=0 BD_DIMS=64 BD_EPOCHS=5 BD_NTEST=2000 .venv/bin/python -I scripts/wm_anticollapse.py
BD_TAG=_smoke BD_SEED_LIST=0 BD_LENGTHS=32,64 BD_EPOCHS=5 BD_NTEST=1000 .venv/bin/python -I scripts/wm_length.py
BD_TAG=_smoke BD_SEED_LIST=0 BD_DIMS=64 BD_EPOCHS=5 BD_NTEST=2000 .venv/bin/python -I scripts/wm_detach.py

rm results/*_smoke*.json
```

Two of these check more than "it did not crash". E1's three baselines are closed-form, so they
reproduce the committed values exactly even at five epochs. E5's detached arms are numerically
identical to the reward-only arm at any epoch count, because cutting the gradient leaves the
encoder's training bit-for-bit unchanged.

### Notes on running

- **Each script writes its JSON once, at the end.** `Ctrl-C` is always safe: it loses that shard
  and cannot leave a partial file. Nothing is appended in place.
- **Latent width 128 on HIS3 needs more than 4 GB of GPU memory.** The evaluation step batches
  4,096 sequences through a 171-position attention layer (`scripts/wm_order.py:316`). On a smaller
  card, reduce that chunk: rows in a batch never interact (`batch_first=True`, `dropout=0.0`, no
  batch-wise normalisation), so chunk size changes peak memory and nothing else.
- **A partial sweep still produces a verdict.** The scorer takes the best world-model arm over
  whichever arms it finds, so a shard with missing arms yields a verdict about fewer arms. Keep
  experimental runs under their own tag.

## The other scripts

The remaining 23 scripts produce the paper's supporting measurements. Each writes a JSON file and,
where there is a paired `*_report.py`, a Markdown summary in `results/`.

| script | what it measures |
|---|---|
| `wm_thesis.py` | the core ablation: do the world-model objectives beat a reward head alone, on a synthetic landscape |
| `wm_real.py`, `wm_real_report.py` | the same ablation on a real protein (HIS3) |
| `wm_perpos.py`, `wm_perpos_report.py` | whether per-position auxiliary heads rescue the inverse head |
| `wm_inv_probe.py` | why the inverse head costs precision — probes the mechanism rather than asserting it |
| `wm_planning.py`, `wm_planning_report.py` | latent rollout as a search accelerator, on a cost–quality frontier |
| `wm_rl.py`, `wm_rl_report.py` | an actor trained on imagined latent rollouts, against exact and random references |
| `wm_report.py` | merges the objective and capacity sweeps into one set of tables |
| `crossover.py` | where modelling stops beating screening as variable-region size grows (synthetic) |
| `crossover_real.py`, `crossover_real_report.py` | the same crossover on real assays, pool size held fixed |
| `his3_scale_test.py` | whether the learned representation earns its place at realistic protein scale |
| `his3_diagnostic.py` | why model-guided selection loses to screening on HIS3 and nowhere else |
| `tail_separation.py` | whether tail separation predicts when modelling beats screening |
| `metric_inversion.py` | whether rank correlation inverts the model-class ordering across the benchmark |
| `assay_composition.py` | mutation-order composition of every ProteinGym assay |
| `paper_*.py` | generate the paper's tables and figures from committed results |

## Tests

```bash
.venv/bin/python -m pytest tests -q
```

336 tests, 7 skipped without the input corpora. They cover the library and, importantly, the
experiment harnesses themselves: that the test mutation orders really are unseen, that the
unprotected arm really does pass gradient to its target, that the fixed-per-site arm really holds
reads-per-site constant, and that detaching both ends really denies the encoder the inverse head's
gradient. A test here fails if an intervention is not what it is described as.

## Deliberately not here

Working notes, planning documents, earlier-phase scripts and results, model checkpoints, embedding
caches, and the PDFs of cited papers. All remain in `bio_dreamer`.

`plan.yaml` and `PREREGISTRATION.md` refer in places to the project's research plan, a working
document kept in `bio_dreamer`. Nothing reads it, and nothing here depends on it: every registered
threshold and every reading attached to a possible outcome is recorded in `plan.yaml` and
`PREREGISTRATION.md` themselves.

## License

MIT. See `LICENSE`.
