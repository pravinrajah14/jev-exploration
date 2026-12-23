# Fresh-lockbox follow-up (v3)

## Questions

1. Is rule-aligned routing error actually useful for predicting task errors or
   deciding whether a fallback will improve the next-token prediction?
2. Do experts fail to specialize because the task-only objective does not
   reward rule-specific behavior, or because the architecture cannot learn
   rule-specific behavior?

The v2 study's top-expert ECE is a **routing proxy**, not the calibration of
next-token correctness. The two must be measured separately.

## Protocol

Four rule-balanced partitions, selected once with split seed 2027: 4,000
training contexts, 500 calibration, 500 policy selection, 1,000 final test.
The three holdout partitions were never used in any v2 seed (0, 1, 2).
The input contexts are pairwise disjoint and ambiguous rules are excluded.
All compared models use the same partition; the lockbox estimates performance
on novel contexts from the same four rules, not unseen rules. The training
partition uses previously seen contexts so the three holdouts can be clean.
The two planned follow-ups share this test set; it should not be used for
subsequent hyperparameter tuning. Reserve a new holdout for future iterations.

## Experiment A: risk, coverage and fallback utility

Five paired CPU model seeds (20 epochs each), one frozen hard top-1 checkpoint
per seed. Compute the initial top-1 prediction and counterfactual uniform
mixture of the same four expert outputs. Fit scalar temperatures by multiclass
NLL on calibration labels only. The learned score heads use identical
standardized features (pooled hidden state, task and router maximum
probability, task entropy); logistic heads predict either aligned routing
error or actual task error, while a ridge head predicts signed change in
correctness if deferred. Hyperparameters are fixed. The router alignment is
chosen from training examples before calibration.

Compare label-free rankings at predefined 0%, 10%, 25%, 50%, 75% and 100%
deferral budgets. These exact-budget comparisons use test scores, not test
labels. For deployable thresholds, independently fit the cutoff on the
policy-selection set and report actual held-out coverage; results are included
in the JSON. The label-aware utility oracle sorts by true gain and is only a
non-deployable bound. It is not a baseline one can implement at inference.

At a 25% matched deferral budget:

| Policy | Error among kept predictions | End-to-end accuracy | AURC ↓ |
|---|---:|---:|---:|
| Random | 27.7% | 67.8% | 0.292 |
| Router confidence (calibrated) | 16.2% | 71.3% | 0.125 |
| Aligned-rule error head | 27.1% | 67.3% | 0.295 |
| Task confidence (raw) | 7.5% | 73.4% | 0.054 |
| Task confidence (calibrated) | 7.5% | 73.3% | 0.054 |
| Task-error head | 7.2% | 73.2% | 0.053 |
| Fallback utility head | 15.6% | 72.5% | 0.106 |
| Label-aware utility oracle | 22.1% | 74.9% | — |

No-deferral top-1 accuracy: **72.38%**. Always defer: **52.18%**.
All 25%-deferral policies have effective expert count 1.75 per example
(assuming the initial expert output is reused; 1+3×deferral fraction).
The experiment computes both alternatives offline; no wall-clock speedup is
claimed. AURC integrates selective risk over all nonempty coverage levels.

The task-error head reduced binary task-error ECE from 0.096 (raw task
confidence) to 0.036, Brier score from 0.074 to 0.058. Multiclass temperature
scaling alone did not improve the binary event calibration on this split:
top-label error ECE was 0.166. Optimizing multiclass NLL on validation
is not equivalent to optimizing binary calibration on test.

Routing alignment (31.4% mean test agreement) is a weak error target: its
learned head performs about like random deferral. Task confidence provides
far better error ranking. But the uniform fallback is worse than top-1;
there are only about 25.4 useful versus 227.4 harmful possible replacements
per 1,000 examples. At 25% deferral, raw task confidence yields mean paired
accuracy gain +1.00 pp (sample SD 1.32 pp, 4/5 seeds positive); the task-error
head yields +0.86 pp (SD 1.15 pp). These small gains do not justify claiming
a robust accuracy/compute improvement. The label-aware oracle can gain only
2.54 pp at that budget, before any real policy imperfections.

![Selective risk and fallback accuracy](../assets/selective_routing.png)

## Experiment B: what produces functional specialization?

Three paired CPU model seeds (20 epochs each), same train/test partition,
encoder/expert architecture, optimizer and minibatch order. Four training
conditions: always route to one shared expert; task-only hard routing;
task loss plus rule-ID router cross-entropy; and ground-truth rule dispatch
during training with a learned router at test. Rule labels are available to
the supervised conditions during training only. The oracle-training condition
does **not** receive rule labels for its primary test dispatch.

| Training condition | Task accuracy (mean ± sample SD) | Rule alignment | Functional gap (pp) |
|---|---:|---:|---:|
| Shared single expert | 73.33 ± 0.81% | — | — |
| Task only | 71.90 ± 2.15% | 33.40% | +5.39 |
| Rule-supervised | 72.90 ± 0.60% | 83.73% | +52.80 |
| Oracle-dispatched training | 68.90 ± 2.62% | 90.43% | +73.83 |

The functional gap compares forced rule-aligned expert accuracy with mean
forced nonaligned expert accuracy. The unsupervised permutation is fitted on
training routes only; supervised conditions use predeclared expert IDs. A
separate functional assignment optimized on training task accuracy and
per-rule/per-expert test matrices are stored in the JSON. Forced dispatch
using test rule labels is a diagnostic, not a deployable inference result.

A frozen linear rule probe on the shared encoder attains 34.1% (one shared
expert), 38.2% (task only), 88.3% (rule supervision), and 93.0% (oracle
training). Rule supervision induces strong **functional** specialization and
rule representations, not merely expert-ID agreement. It does not improve
overall task accuracy in these three runs. The shared encoder and one expert
are already sufficient to solve much of the task; one active expert is a
compute-matched reference, not a separately parameter-matched model. We
cannot establish that unsupervised MoEs generally fail to specialize, nor
that their capacity is irrelevant on harder tasks.

![Specialization and task accuracy](../assets/specialization.png)

## Reproduction

```bash
OMP_NUM_THREADS=1 python -m experiments.selective_routing --seeds 5 --epochs 20
OMP_NUM_THREADS=1 python -m experiments.specialization --seeds 0 1 2 --epochs 20
python -m experiments.plot_followup
python -m pytest -q
```

Raw per-seed metrics: [selective routing](../results/selective_routing.json),
[specialization](../results/specialization.json). The split generator and
policy metrics have regression tests. Sample deviations reflect training
seed variability on the same test contexts, not independent population
uncertainty. All results concern a small deterministic synthetic task.
