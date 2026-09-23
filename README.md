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
- Full pipeline: synthetic data generation -> model -> four router configs, soft or hard-top-k mixing ->
  training loop (with an optional load-balancing auxiliary loss) -> post-hoc temperature calibration ->
  evaluation (accuracy, expert-purity, ECE) -> plot + JSON output.
- `pytest` -- 35 tests, all passing, including gradient-flow checks (soft and hard routing both), a check
  that a decoupled gate's routing decisions are provably temperature-invariant, and a check that
  `load_balancing_loss` actually hits its theoretical min/max at perfect balance / full collapse.
- `python train.py --config configs/quick.json`, `configs/compare_all.json`, and `configs/hard_routing.json`
  -- all actually run, end-to-end, from a bare `git clone` + `pip install`.
- The results reported below (decoupling recovers standard-gate accuracy while keeping jev-level
  calibration; hard top-1 routing does *not* fix specialization purity; hard routing has a real, messy
  interaction with the abstain mechanism) are real, not illustrative -- see `results/compare_all.json` and
  `results/hard_routing.json` for the raw numbers.

**In progress / open, not swept under the rug:**
- **Expert-utilization purity is still unsolved.** Sat at ~0.31 for all four soft-mixing configs, and
  hard top-1 routing + a load-balancing loss didn't move it either (0.330 for `standard`, essentially
  unchanged) -- ruling out the leading hypothesis from the previous version of this section. Whatever
  governs specialization in this setup, it isn't soft-vs-hard mixing. Next hypothesis in "Where this
  could go next" below.
- **Hard routing + load-balancing loss interacts badly with the abstain mechanism.** `jev_decoupled`'s
  abstain rate jumped from 3.9% (soft) to 81% (hard) once the load-balancing loss was added -- accuracy
  and ECE numbers still looked fine, but likely because abstaining (which produces an exactly-uniform
  mixture) is a cheap way to satisfy the loss's balance term without genuinely specializing. Leading
  hypothesis, not yet verified or fixed -- top item below.
- `standard`'s ECE improved sharply under hard routing alone (0.450 -> 0.048) with no calibration
  mechanism involved. Not understood yet, not obviously related to the questions this experiment set out
  to answer, but too large to ignore.
- `JevStyleGate`'s abstain threshold is implicit (whichever of "unsure" vs. top expert has higher
  probability wins), not a tunable value. Not yet swept.

**Not started (no code exists for these, listed so scope is honest, not because they're promised):**
- Per-token routing (current routing is per-example, on a pooled state -- deliberate, mirrors how
  Jev/System-One itself works, but means this isn't directly comparable to token-level MoE like Switch
  Transformer or Mixtral without further work).
- Top-2 (or general top-k > 1) hard routing -- `apply_top_k` supports it and has a unit test, but no
  experiment has actually run with it yet, only top-1.
- Anything beyond toy scale. 4 experts, 4 rules, a ~30K-parameter model, one synthetic task. The
  *relative* comparison between configs is real; the absolute numbers are not meant to generalize.

## Project structure

```
train.py                 # entrypoint: runs an experiment from a config, writes results/ + assets/
configs/
  standard.json           # standard-gate-only run
  jev.json                # jev-gate-only run
  compare.json             # standard vs jev, 3 seeds, 20 epochs (the original 2-arm result)
  compare_all.json          # all four routers, soft mixing, 3 seeds, 20 epochs -- the main Results table
  hard_routing.json          # standard + jev_decoupled, hard top-1 + load-balancing loss, 3 seeds
  quick.json                  # all four routers, 1 seed, 8 epochs -- fast sanity check (~1s)
jev_gate/
  data.py                  # synthetic 4-rule next-token task + ground-truth rule_id (eval-only)
  model.py                 # MoEModel: embed -> transformer encoder -> pooled state -> router -> experts, optional hard top-k
  routers.py                # StandardGate, StandardGate+calibration, JevStyleGate (coupled/decoupled)
  routing_utils.py            # apply_top_k (hard expert selection) + load_balancing_loss
  trainer.py                   # train_router(): the train / calibrate / evaluate loop
  metrics.py                    # expert-alignment purity (brute-force permutation) and ECE
  plotting.py                    # results -> assets/*.png bar chart
tests/                    # pytest, 35 tests -- shapes, gradients, calibration properties, training smoke tests
results/                  # JSON output per run (compare_all.json + hard_routing.json are the Results reference)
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

**Open question from the first four configs**: expert purity was ~0.31 for all of them -- barely above the
0.25 floor -- regardless of accuracy or calibration. The leading hypothesis was soft mixing: none of those
four configs use hard top-k routing, so there was no training pressure to specialize the way real MoE
systems create with discrete routing + a load-balancing loss. Tested next -- see below.

### Does hard routing fix specialization? (`configs/hard_routing.json`)

Implemented hard top-1 routing (`jev_gate/routing_utils.py`: `apply_top_k` zeros every expert but the
highest-weight one, renormalized) plus a Switch-Transformer-style load-balancing auxiliary loss, and ran
it on `standard` (no abstain option, the clean test) and `jev_decoupled` (to check whether hard routing
breaks the calibration fix above). 3 seeds, 20 epochs, same data sizes as above (raw numbers:
`results/hard_routing.json`):

| router (top_k=1)     | accuracy | expert purity | abstain rate | ECE    | temperature |
|-----------------------|---------:|---------------:|--------------:|-------:|-------------:|
| standard               |    0.999 |          0.330 |         0.000 | 0.0476 |        1.000 |
| jev_decoupled          |    0.999 |          0.316 |         0.809 | 0.0851 |        2.309 |

**Hard routing did not fix specialization -- the leading hypothesis was wrong.** `standard`'s purity moved
from 0.314 (soft) to 0.330 (hard): noise, not a real change. This is the clean test case (no abstain
option to confound it), and it directly answers the question: hard top-1 routing + a load-balancing loss,
on their own, don't create the specialization pressure I expected. Whatever's suppressing purity in this
setup, it isn't soft-vs-hard mixing. Purity is still an open question.

**Unexpected bonus finding**: `standard`'s ECE dropped sharply just from switching to hard routing (0.450
-> 0.048) with *zero* calibration mechanism involved (`temperature` stayed at 1.0 -- this is the raw,
uncalibrated softmax). Forcing the router to commit to one expert per example apparently makes its raw
confidence numbers much more honest on its own, as a side effect of the training dynamics, not because
anything was calibrated. Not something I was looking for; worth understanding better before reading too
much into it.

**A second, genuinely confounding finding, and the reason "without undoing the calibration result" isn't
a clean "yes"**: `jev_decoupled`'s abstain rate exploded to 81% under hard routing + the load-balancing
loss (it was 3.9% under soft mixing). Accuracy stayed at 0.999 and ECE even improved slightly (0.115 ->
0.085) -- so *numerically* the calibration result survived. But those good numbers are now being produced
by a router that hedges (falls back to the uniform mixture) on 4 out of 5 examples, not one that's
confidently and correctly committing most of the time -- a materially different, much less useful
behavior than what "jev_decoupled" was measured doing in the soft-mixing comparison above, even though
the headline metrics look fine or better. **Leading hypothesis, not yet verified**: the load-balancing
loss and the abstain mechanism interact badly. The loss rewards the router for keeping its average
per-expert probability mass (`P_i` in `load_balancing_loss`) close to uniform across the batch -- and an
abstained example's mix_weights is *already exactly uniform* (that's what abstaining does). Abstaining on
most examples is a cheap way to satisfy the balance objective without doing the harder work of genuinely
distributing confident, correct decisions evenly across experts. If true, the fix is to exclude abstained
examples from the `f_i`/`P_i` computation in `load_balancing_loss`, so the loss can't be satisfied by
punting instead of specializing -- untested, next thing to try.

## Where this could go next

Ranked by how much a single experiment would tell us, not by how interesting it sounds. The decoupling
fix and the hard-routing experiment from earlier versions of this list are both done now (see Results
above); this is the updated list.

1. **Exclude abstained examples from the load-balancing loss.** Directly tests the leading hypothesis
   from the hard-routing result above: that abstaining is a cheap shortcut for satisfying the
   load-balancing objective (an abstained example's mix_weights is already exactly uniform, which is
   exactly what the loss rewards), and that's why `jev_decoupled`'s abstain rate exploded to 81% under
   hard routing instead of purity improving. Compute `f_i`/`P_i` in `load_balancing_loss` only over
   non-abstained examples in the batch, so the router can't satisfy the balance term by punting. Small,
   targeted change to `jev_gate/routing_utils.py` + a call-site update in `MoEModel.forward`.
2. **Understand why hard routing alone improved `standard`'s calibration** (ECE 0.450 -> 0.048, with
   zero calibration mechanism -- temperature stayed at 1.0). Not yet explained, possibly more interesting
   than the purity question this experiment set out to answer. Worth a closer look at what hard commitment
   does to the router's logit distribution during training before assuming it's a robust effect.
3. **Give the task genuine ambiguity.** The current 4 rules are deterministic and non-overlapping --
   there's no example where the "correct" expert is actually uncertain. Real typed-decision models are
   valuable specifically when the true answer *is* uncertain (noisy labels, ambiguous inputs). Blending
   two rules probabilistically per sequence, or adding label noise, would test whether the abstention
   mechanism behaves sensibly under real uncertainty rather than just optimization-artifact uncertainty.
   Also might finally explain purity: maybe it's not soft-vs-hard mixing or abstention, but that 4
   perfectly-separable deterministic rules don't create pressure to specialize at all, regardless of
   routing mechanism.
4. **Per-token routing.** The most architecturally faithful to real MoE (Switch Transformer, Mixtral),
   and the biggest lift -- requires deciding how a typed per-example decision generalizes to a per-token
   one. Lower priority than 1-3 since it's a bigger scope jump for an unclear payoff at this project's
   current scale.
5. **Sweep top_k=2, the abstain threshold, or expert/rule count ratios.** Cheaper than 1-4: see how
   purity, abstain rate, and calibration move under top-2 instead of top-1, or as expert capacity and
   rule count diverge (e.g. 8 experts for 4 rules) -- worth doing alongside whichever of 1-4 comes next,
   not instead of it.

## Design decisions and things I changed my mind on

- **Routing on a pooled per-example state, not per-token.** Deliberately mirrors how Jev/System-One
  actually works (one typed decision over a whole state), at the cost of not being directly comparable
  to real token-level MoE. Considered per-token routing first; dropped it because it would have required
  deciding how a typed probability-distribution output combines with per-token hidden states, which
  doesn't have an obvious answer and would have doubled the scope before the core question (does
  calibration help?) was even answered once.
- **Soft mixture instead of hard top-k routing, at first.** Real MoE routes hard with a load-balancing
  auxiliary loss. I chose soft (differentiable weighted-sum) mixing initially to avoid discrete-routing
  gradient estimators and keep the router's *calibration* behavior the isolated variable, and guessed that
  this was probably why expert purity stayed near chance. Built hard top-1 routing + the load-balancing
  loss specifically to test that guess -- and it was wrong: purity barely moved (0.314 -> 0.330 for
  `standard`). Glad I built it as a real, measured test instead of just writing "soft mixing is probably
  why" into the README as a conclusion and moving on.
- **Abstained examples are exempt from hard top-k truncation, by design, not by accident.** `apply_top_k`
  skips truncation wherever the router abstained, because an abstain fallback is already a uniform
  distribution -- hard-selecting its "top-1" would deterministically collapse that intentional hedge onto
  whichever expert `torch.topk`'s tie-break prefers (lowest index), silently turning "spread the risk"
  into "arbitrarily commit to expert 0." Getting this right mattered: it's also what exposed the
  load-balancing/abstain interaction in Results (abstaining became a cheap way to satisfy the loss's
  balance term precisely because it produces that same uniform distribution).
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
