# jev-gate

A small Mixture-of-Experts model where the router is a [Jev/System-One](https://www.jevai.org/)-style
calibrated typed-decision gate (explicit "unsure" option, post-hoc temperature scaling) instead of the
usual linear-layer-plus-softmax gate. Built to answer one narrow question fast and cheaply -- does a
calibration-focused router actually produce more trustworthy confidence than a standard MoE gate? -- at
toy scale, before it would be worth anyone's time at real model scale. Prioritizes honest, measured
comparisons over polish: everything reported below comes from an actual training run you can reproduce
in the commands further down, not a hand-picked or hoped-for number.

![standard gate vs jev-style gate](assets/compare.png)

## Status

**Working, verified against a real fresh clone (not just my own dev environment):**
- Full pipeline: synthetic data generation -> model -> both routers -> training loop -> post-hoc
  temperature calibration -> evaluation (accuracy, expert-purity, ECE) -> plot + JSON output.
- `pytest` -- 20 tests, all passing, including gradient-flow checks and a check that temperature scaling
  changes confidence without changing which expert wins.
- `python train.py --config configs/quick.json` and `configs/compare.json` -- both actually run,
  end-to-end, from a bare `git clone` + `pip install`.
- The result reported below (Jev-style gate: ~4x better calibrated, ~7 points lower accuracy) is real,
  not illustrative -- see `results/compare.json` for the raw numbers behind it.

**In progress / open, not swept under the rug:**
- Expert-utilization purity sits at ~0.31 for *both* routers, barely above the 0.25 random-chance floor,
  despite both reaching near-perfect task accuracy -- i.e. routing isn't cleanly specializing by the
  intended task categories. Flagged and reasoned about in Results below, not yet root-caused.
- Only soft (weighted-sum) mixing is implemented. Hard top-1/top-2 routing with a load-balancing loss --
  the way real MoE systems route -- is not built, and is the most likely candidate for fixing the purity
  issue above.
- `JevStyleGate`'s abstain threshold is implicit (whichever of "unsure" vs. top expert has higher
  probability wins), not a tunable value. Not yet swept.

**Not started (no code exists for these, listed so scope is honest, not because they're promised):**
- Per-token routing (current routing is per-example, on a pooled state -- deliberate, mirrors how
  Jev/System-One itself works, but means this isn't directly comparable to token-level MoE like Switch
  Transformer or Mixtral without further work).
- Anything beyond toy scale. 4 experts, 4 rules, a ~30K-parameter model, one synthetic task. The
  *relative* comparison between routers is real; the absolute numbers are not meant to generalize.

## Project structure

```
train.py                 # entrypoint: runs an experiment from a config, writes results/ + assets/
configs/
  standard.json           # standard-gate-only run
  jev.json                # jev-gate-only run
  compare.json             # both routers, 3 seeds, 20 epochs -- what Results below reports
  quick.json               # both routers, 1 seed, 8 epochs -- fast sanity check (~1s)
jev_gate/
  data.py                  # synthetic 4-rule next-token task + ground-truth rule_id (eval-only)
  model.py                 # MoEModel: embed -> transformer encoder -> pooled state -> router -> experts
  routers.py                # StandardGate (plain softmax) and JevStyleGate (abstain + temperature)
  trainer.py                  # train_router(): the train / calibrate / evaluate loop
  metrics.py                   # expert-alignment purity (brute-force permutation) and ECE
  plotting.py                   # results -> assets/*.png bar chart
tests/                    # pytest, 20 tests -- shapes, gradients, calibration properties, a training smoke test
results/                  # JSON output per run (compare.json checked in as the reference for Results below)
assets/                   # generated plots, checked in since the README embeds them
LICENSE                   # MIT
pyproject.toml
```

## Install

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Needs Python >=3.10. Pulls in `torch`, `matplotlib`, `pytest`. No GPU required -- runs on CPU or Apple
Silicon MPS (auto-detected; override with `--device`).

## Quickstart

```bash
pytest                                         # 20 tests, ~2-7s
python train.py --config configs/quick.json    # fast sanity check: trains both routers, ~1 epoch/s, prints a real accuracy/ECE table
python train.py --config configs/compare.json  # the exact numbers and plot in Results below, ~30-60s
```

Each `train.py` run writes `results/<config-name>.json` (raw numbers) and, when more than one router is
configured, `assets/<config-name>.png` (the bar chart). CLI flags (`--seeds`, `--epochs`, `--routers`,
`--n-train`, `--device`, ...) override whatever's in the config file -- `python train.py --help`.

## Results

`python train.py --config configs/compare.json` -- 3 seeds, 20 epochs, 4000 train / 500 val / 500 test
examples (raw numbers: `results/compare.json`):

| router   | accuracy | expert purity | abstain rate | ECE    | temperature |
|----------|---------:|---------------:|--------------:|-------:|-------------:|
| standard |    0.997 |          0.315 |         0.000 | 0.4510 |        1.000 |
| jev      |    0.934 |          0.307 |         0.051 | 0.1105 |        4.123 |

**The calibration gate's confidence is meaningfully more trustworthy** -- ECE 0.11 vs. 0.45, a ~4x
reduction -- at a real, measured cost in task accuracy (93.4% vs. 99.7%). Not a free lunch: abstaining
and falling back to a uniform mixture instead of committing to a specialist trades away some raw
performance for confidence that actually means what it claims. The learned temperature (~4.1) says the
same thing from the other direction -- the raw pre-calibration logits were substantially overconfident,
and it took dividing by ~4 to bring stated confidence back in line with actual accuracy.

**Open question, reported honestly rather than hidden**: expert purity is ~0.31 for *both* routers --
barely above the 0.25 floor four-way random assignment would give you -- despite both reaching
near-perfect task accuracy. The network is solving the task without routing cleanly along the
human-intended rule boundaries. Untested guesses at why: soft mixing gives no training pressure to
specialize the way hard top-1 routing would; 4 experts may be more capacity than 4 genuinely-separable
sub-tasks need; the pooled single-vector state may not preserve enough information to cleanly
distinguish all 4 rules. Whether Jev-style routing helps or hurts *specialization* specifically is not
yet answered -- right now this project can only speak to calibration.

## Design decisions and things I changed my mind on

- **Routing on a pooled per-example state, not per-token.** Deliberately mirrors how Jev/System-One
  actually works (one typed decision over a whole state), at the cost of not being directly comparable
  to real token-level MoE. Considered per-token routing first; dropped it because it would have required
  deciding how a typed probability-distribution output combines with per-token hidden states, which
  doesn't have an obvious answer and would have doubled the scope before the core question (does
  calibration help?) was even answered once.
- **Soft mixture instead of hard top-k routing.** Real MoE routes hard with a load-balancing auxiliary
  loss. I chose soft (differentiable weighted-sum) mixing to avoid discrete-routing gradient estimators
  and keep the router's *calibration* behavior the isolated variable. In hindsight this may be exactly
  why expert purity stayed low for both routers (see Results) -- worth revisiting, not something I'd
  claim I got right the first time.
- **Built the synthetic task around a ground-truth `rule_id` specifically so purity and calibration
  would be measurable**, not just plausible-looking. Realized partway through the first version that
  without a known "correct" routing target, there'd be no way to check whether either router's
  confidence meant anything -- the whole project would have been vibes.
- **Fresh-clone install was actually broken** until this audit: `pip install -e ".[dev]"` failed with a
  setuptools multi-top-level-package error once `configs/`, `assets/`, `results/` existed alongside
  `jev_gate/`. My own dev `.venv` was installed before those directories existed, so I didn't catch it
  until testing from a real clean clone. Fixed with an explicit `[tool.setuptools.packages.find]`
  entry in `pyproject.toml` -- worth remembering that an editable install in an already-set-up venv
  doesn't prove a fresh clone will actually install.
- **No `src/` layout, no `notebooks/`/`experiments/` folders.** Looked at how a couple of well-regarded
  small research repos (nanoGPT, pytorch-template) are structured before organizing this one -- neither
  uses `src/`, and I don't have exploratory notebooks to justify a folder for them yet. Didn't want to
  add structure that doesn't reflect anything real.

## License

MIT, see [LICENSE](LICENSE).
