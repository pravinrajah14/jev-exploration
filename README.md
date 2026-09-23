# jev-gate

A small Mixture-of-Experts model where the router is a [Jev/System-One](https://www.jevai.org/)-style
calibrated typed-decision gate (explicit "unsure" option, post-hoc temperature scaling) instead of the
usual linear-layer-plus-softmax gate. Built to answer one narrow question fast and cheaply -- does a
calibration-focused router actually produce more trustworthy confidence than a standard MoE gate? -- at
toy scale, before it would be worth anyone's time at real model scale. Prioritizes honest, measured
comparisons over polish: everything reported below comes from an actual training run you can reproduce
in the commands further down, not a hand-picked or hoped-for number.

![four-way router comparison](assets/compare_all.png)

## Status

**Working, verified against a real fresh clone (not just my own dev environment):**
- Full pipeline: synthetic data generation -> model -> four router configs -> training loop -> post-hoc
  temperature calibration -> evaluation (accuracy, expert-purity, ECE) -> plot + JSON output.
- `pytest` -- 25 tests, all passing, including gradient-flow checks and a check that a decoupled gate's
  routing decisions are provably temperature-invariant (dividing every logit by the same constant can't
  change an argmax or a pairwise comparison) while its coupled counterpart is not.
- `python train.py --config configs/quick.json` and `configs/compare_all.json` -- both actually run,
  end-to-end, from a bare `git clone` + `pip install`.
- The result reported below (decoupling recovers standard-gate accuracy while keeping jev-level
  calibration; plain post-hoc temperature scaling alone gets most of the calibration benefit without
  needing abstention) is real, not illustrative -- see `results/compare_all.json` for the raw numbers.

**In progress / open, not swept under the rug:**
- Expert-utilization purity sits at ~0.31 for *all four* router configs, barely above the 0.25
  random-chance floor, regardless of accuracy or calibration -- routing isn't cleanly specializing by the
  intended task categories, and none of the changes tested so far touch it. Leading hypothesis: soft
  mixing gives no training pressure to specialize the way hard top-k routing would. Untested.
- `JevStyleGate`'s abstain threshold is implicit (whichever of "unsure" vs. top expert has higher
  probability wins), not a tunable value. Not yet swept.
- Only soft (weighted-sum) mixing is implemented anywhere in this project. Hard top-1/top-2 routing with
  a load-balancing loss -- the way real MoE systems route -- is not built, and is the top item in "Where
  this could go next" below.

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
  compare.json             # standard vs jev, 3 seeds, 20 epochs (the original 2-arm result)
  compare_all.json          # all four routers, 3 seeds, 20 epochs -- what Results below reports
  quick.json                 # all four routers, 1 seed, 8 epochs -- fast sanity check (~1s)
jev_gate/
  data.py                  # synthetic 4-rule next-token task + ground-truth rule_id (eval-only)
  model.py                 # MoEModel: embed -> transformer encoder -> pooled state -> router -> experts
  routers.py                # StandardGate, StandardGate+calibration, JevStyleGate (coupled/decoupled)
  trainer.py                  # train_router(): the train / calibrate / evaluate loop
  metrics.py                   # expert-alignment purity (brute-force permutation) and ECE
  plotting.py                   # results -> assets/*.png bar chart
tests/                    # pytest, 25 tests -- shapes, gradients, calibration properties, training smoke tests
results/                  # JSON output per run (compare_all.json checked in as the Results reference)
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
pytest                                             # 25 tests, ~2-7s
python train.py --config configs/quick.json        # fast sanity check: trains all 4 routers, ~1 epoch/s, prints a real accuracy/ECE table
python train.py --config configs/compare_all.json  # the exact numbers and plot in Results below, ~60-90s
```

Each `train.py` run writes `results/<config-name>.json` (raw numbers) and, when more than one router is
configured, `assets/<config-name>.png` (the bar chart). CLI flags (`--seeds`, `--epochs`, `--routers`,
`--n-train`, `--device`, ...) override whatever's in the config file -- `python train.py --help`.

## Results

`python train.py --config configs/compare_all.json` -- 3 seeds, 20 epochs, 4000 train / 500 val / 500
test examples, all four router configs (raw numbers: `results/compare_all.json`):

| router               | accuracy | expert purity | abstain rate | ECE    | temperature |
|----------------------|---------:|---------------:|--------------:|-------:|-------------:|
| standard              |    0.997 |          0.314 |         0.000 | 0.4495 |        1.000 |
| standard_calibrated   |    0.931 |          0.315 |         0.000 | 0.1360 |        4.076 |
| jev                   |    0.930 |          0.309 |         0.041 | 0.1079 |        4.124 |
| jev_decoupled         |    0.997 |          0.305 |         0.039 | 0.1154 |        4.120 |

(plot at the top of this README)

**The original tradeoff was mostly a coupling artifact, not something inherent to calibration or
abstention.** `jev_decoupled` gets `standard`'s accuracy (0.997, matching almost exactly) *and* `jev`'s
calibration (ECE 0.115 vs. 0.108 -- essentially the same). The fix was cheap: `jev_decoupled` makes every
routing decision (which expert, whether to abstain, how the mixture is weighted) from raw,
uncalibrated logits, and only uses the fitted temperature to compute the confidence *number reported for
metrics* -- never letting calibration change what the router actually does, only how honestly it
describes what it did. Comparing `jev` (accuracy 0.930) against `jev_decoupled` (0.997) isolates that
~7-point gap as almost entirely the cost of reusing one temperature for two jobs, not the cost of having
an abstention mechanism at all.

The other split tells a second, independent story: `standard_calibrated` (post-hoc temperature, no
abstain option) gets ECE 0.136 -- nearly all the way from `standard`'s 0.45 to `jev`'s 0.108 -- **without
needing abstention at all**. So calibration alone (simple temperature scaling on any router) does most of
the work; the explicit "unsure" option adds a further, smaller improvement on top (0.136 -> 0.108) at the
cost of the same coupling problem `jev_decoupled` fixes. If you only have budget for one change to an
existing MoE router, post-hoc temperature scaling alone gets you most of the calibration benefit for
free -- no architecture change needed.

**Open question, still not resolved**: expert purity is ~0.31 for *all four* routers -- barely above the
0.25 floor four-way random assignment would give you -- regardless of accuracy or calibration. Whatever
governs purity is orthogonal to both of the variables tested here. The leading hypothesis is still soft
mixing (see below): none of these four configs use hard top-k routing, so there's no training pressure to
specialize the way real MoE systems create with discrete routing + a load-balancing loss.

## Where this could go next

Ranked by how much a single experiment would tell us, not by how interesting it sounds. #1 and #2 from
the previous version of this list are now done (see Results above); this is the updated list.

1. **Hard top-1/top-2 routing + a load-balancing loss.** Now the top priority: purity stayed at chance
   across all four configs tried so far, all of which use soft mixing. Directly tests whether forcing the
   router to commit to one expert (instead of always blending all of them) creates the specialization
   pressure that's currently missing. Needs a different training approach (straight-through estimator or
   an explicit load-balancing auxiliary loss), so it's a real architectural change, not a config tweak.
2. **Give the task genuine ambiguity.** The current 4 rules are deterministic and non-overlapping --
   there's no example where the "correct" expert is actually uncertain. Real typed-decision models are
   valuable specifically when the true answer *is* uncertain (noisy labels, ambiguous inputs). Blending
   two rules probabilistically per sequence, or adding label noise, would test whether the abstention
   mechanism behaves sensibly under real uncertainty rather than just optimization-artifact uncertainty.
3. **Per-token routing.** The most architecturally faithful to real MoE (Switch Transformer, Mixtral),
   and the biggest lift -- requires deciding how a typed per-example decision generalizes to a per-token
   one. Lower priority than 1-2 since it's a bigger scope jump for an unclear payoff at this project's
   current scale.
4. **Sweep the abstain threshold / vary num experts vs. num rules.** Cheaper than 1-3: see how purity,
   abstain rate, and calibration move as expert capacity and rule count diverge (e.g. 8 experts for 4
   rules, or vice versa) -- worth doing alongside whichever of 1-3 comes next, not instead of it.

#1 and #2 are both small, targeted changes to `jev_gate/routers.py` and `jev_gate/trainer.py` -- worth
doing together since they're testing two sides of the same coupling. #3 is a real architectural change
(discrete routing needs a different training approach: straight-through estimator or an explicit
load-balancing loss term). #4 and #5 are bigger scope changes best done after 1-3 narrow down what's
actually going on.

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
- **Assumed the accuracy/calibration tradeoff was real, then found it mostly wasn't.** The first version
  of this project reported "calibration costs ~7 points of accuracy" as if that were an inherent property
  of Jev-style routing. Looking closer at *why* found that a single fitted temperature was shaping both
  the reported confidence and the actual operational mixture weights -- two things that don't need to be
  the same value. Splitting them (`jev_decoupled`) recovered almost all the accuracy while keeping almost
  all the calibration benefit. The lesson: when a tradeoff shows up between two things a model reports
  and a model does, check whether they're actually forced to share a mechanism before believing the
  tradeoff is fundamental.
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
