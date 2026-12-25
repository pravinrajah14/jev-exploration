# jev-gate

[![tests](https://github.com/pravinrajah14/jev-exploration/actions/workflows/tests.yml/badge.svg?branch=polish%2Frepo-cleanup)](https://github.com/pravinrajah14/jev-exploration/actions/workflows/tests.yml)

An experimental per-example Mixture-of-Experts (MoE) router: can confidence
calibration and explicit deferral improve routing? This study implements five
router variants in a small transformer and evaluates task accuracy,
specialization, calibration, and actual expert dispatch on disjoint synthetic
contexts.

## Independent fallback cascade (v4)

A separate, same-width task model improves the cascade from **72.54% to
74.00% next-token accuracy** at 1.25× estimated MACs (five paired seeds,
+1.46 ± 0.96 percentage points). A larger fallback reaches 74.74% at
2.85× estimated MACs. At the same approximately 1.25× budget, the larger
fallback reaches only 72.66% with the same raw-confidence policy.
Independent training can produce complementary errors even when the
fallback is less accurate on its own.

![Accuracy versus deferral and estimated compute](assets/strong_fallback.png)

[Full cascade experiment](docs/strong_fallback.md) includes calibration and
policy-selected thresholds, random and oracle controls, per-seed results,
and limitations. MAC counts are estimates, not measured latency.

## Findings on a fresh, fixed lockbox

The follow-up evaluates **actual prediction errors**, not only rule-to-expert
agreement, using 1,000 contexts never used in the earlier experiments.

- At 75% coverage, the learned task-error score gives 7.2% error on kept
  predictions versus 27.1% using a learned rule-alignment error score.
- Deferring to a uniform mixture of the same experts yields only small
  accuracy gains at higher compute: raw task confidence improves accuracy
  from 72.38% to 73.38% at 1.75 instead of 1 expert per example
  (+1.00 ± 1.32 pp across five seeds).
- Training-only rule supervision raises functional specialization from
  +5.4 to +52.8 pp (aligned versus nonaligned experts) but does not outperform
  the one-active-expert baseline on this task.

![Risk–coverage and accuracy–compute comparisons](assets/selective_routing.png)

See [the follow-up report](docs/followup.md) for controls, raw data and
limitations. Exact-budget rankings are descriptive; threshold-based
deployable policies are also evaluated in the report's JSON.

## Earlier corrected experiment (v2)

Three seeds, 20 epochs, 4,000/500/500 unique train/validation/test contexts.
Top-expert ECE measures calibration against a frozen, training-derived
rule-to-expert alignment, including the counterfactual choice on deferred rows.

### Soft mixing

| Router | Task accuracy | Top-expert ECE | Defer rate | Experts/example |
|---|---:|---:|---:|---:|
| `standard` | 0.739 | 0.581 | 0.0% | 4.00 |
| `standard_calibrated` | 0.671 | 0.222 | 0.0% | 4.00 |
| `standard_decoupled` | 0.739 | 0.222 | 0.0% | 4.00 |
| `jev` | 0.459 | 0.222 | 80.1% | 4.00 |
| `jev_decoupled` | 0.466 | 0.222 | 80.1% | 4.00 |

![Soft-routing accuracy and calibration](assets/audit_soft.png)

- **Separate confidence from execution.** Post-hoc temperature scaling on
  reported confidence alone reduces top-expert ECE from 0.581 to 0.222 while
  preserving 73.9% next-token accuracy. Using the same temperature to mix
  expert outputs drops accuracy to 67.1%.
- **Explicit deferral does not help here.** The fitted unsure option defers on
  about 80% of examples. Its uniform fallback hurts accuracy; expert alignment
  is only 26.1% (balanced chance is about 25%).

### Hard top-1 routing

| Router | Task accuracy | Top-expert ECE | Defer rate | Experts/example |
|---|---:|---:|---:|---:|
| `standard` | 0.722 | 0.571 | 0.0% | 1.00 |
| `standard_calibrated` | 0.722 | 0.212 | 0.0% | 1.00 |
| `standard_decoupled` | 0.722 | 0.212 | 0.0% | 1.00 |
| `jev` | 0.600 | 0.212 | 75.5% | 3.26 |
| `jev_decoupled` | 0.600 | 0.212 | 75.5% | 3.26 |

![Hard-routing accuracy and calibration](assets/audit_hard.png)

- Sparse dispatch executes one expert per standard-router example. Deferral
  executes all four and raises the Jev variants to about 3.26 experts/example.
- Hard routing improves rule alignment only modestly (28.1%); it does not
  establish meaningful specialization. No throughput speedup is claimed.

The [corrected protocol](docs/audit.md) explains split construction,
calibration, deferral, and limitations. Raw [soft](results/audit_soft.json)
and [hard](results/audit_hard.json) results include per-seed metrics,
committed/deferred accuracy, routing NLL and Brier score. The original results
are [historical only](docs/research_notes.md); they used a flawed evaluation.

## Quickstart

Python 3.10+; CPU is sufficient.

```bash
git clone https://github.com/pravinrajah14/jev-exploration.git
cd jev-exploration
pip install -e ".[dev]"
python -m pytest -q
python train.py --config configs/audit_quick.json --device cpu
python train.py --config configs/audit_soft.json --device cpu
python train.py --config configs/audit_hard.json --device cpu
OMP_NUM_THREADS=1 python -m experiments.selective_routing --seeds 5 --epochs 20
OMP_NUM_THREADS=1 python -m experiments.specialization --seeds 0 1 2 --epochs 20
python -m experiments.plot_followup
OMP_NUM_THREADS=1 python -m experiments.strong_fallback --seeds 5 --epochs 20
python -m experiments.plot_strong_fallback
```

## Project structure

| Path | Contents |
|---|---|
| `jev_gate/routers.py` | Five router controls and validation calibration |
| `jev_gate/model.py` | Pooled-context transformer and expert dispatch |
| `jev_gate/routing_utils.py` | Hard top-k and pre-deferral load balance |
| `jev_gate/data.py`, `metrics.py` | Disjoint synthetic contexts and aligned metrics |
| `jev_gate/trainer.py` | Training, calibration, evaluation |
| `configs/`, `results/`, `assets/` | Reproducible experiments and output |
| `experiments/` | Fresh-lockbox selective routing and specialization |
| `tests/` | Unit and end-to-end regression tests |

This is a small, synthetic per-example routing study, not a claim about
token-level production MoE models or general uncertainty estimation.

MIT, see [LICENSE](LICENSE).
