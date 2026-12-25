# Cascade with independent fallbacks (v4)

## Hypothesis

The uniform mixture in v3 was a weak replacement, so accurate error ranking
could not translate into substantial task gains. Test whether an independently
trained generalist can fix complementary errors, and whether higher capacity
is worth its additional inference compute.

## Method

Use the same 4,000 training contexts as v3 and new rule-balanced 500/500/1,000
calibration/policy/test partitions, all untouched by v2 or v3. Fixed split seed
2028; five paired model seeds, 20 epochs, CPU, batch size 64 and Adam at 0.001.
Only training labels update the neural models. Three models per seed:

- Sparse top-1 initial model: 32-dimensional pooled transformer, one layer,
  four 64-hidden MLP experts, one active expert, 29,861 total parameters.
- Same-width independent generalist: 32 dimensions, one layer, one
  64-hidden MLP expert, 17,186 parameters.
- Larger independent generalist: 64 dimensions, two layers, one
  128-hidden MLP expert, 92,354 parameters.

Both generalists are trained separately with task cross-entropy and separate
initialization; all use the same training data, epoch count and minibatch order
per seed. A fourth alternative is the uniform mixture of the initial model's
four experts, requiring no separate training.

Use the initial model's raw task max-softmax probability, random score, a
calibrated logistic error head, or separate ridge-model expected fallback
utility fit on calibration examples. No fallback output is used at decision
time. Use counterfactual predictions offline; test scores only (not labels)
rank the matched-budget selections. Policy thresholds are fitted on the
separate policy partition and also evaluated on test. The label-aware oracle
is not deployable.

## Compute accounting

Estimate leading matrix-multiply MACs per example (attention projections and
attention products, feedforward layers, active expert MLP, output head,
router). Exclude normalization, elementwise operations, score heads, data
movement and dispatch; this is an analytic proxy, not measured latency or
hardware performance. The initial pass costs 75,904 MACs. Uniform fallback
reuses the initial encoder and selected expert and adds three expert forwards
plus one output-head forward (14,336 MACs). Independent generalists require a
new forward pass costing 75,808 and 561,216 MACs respectively. Cascades pay
the initial cost plus the fallback cost times the fraction deferred.

Matched compute budgets use a floor on the number of selected rows to avoid
exceeding the budget. When a fallback can defer every example below the cap,
its full-defer endpoint saturates; this is not an assertion that using the
entire available budget is optimal. Separately, choose a nominal deferral
threshold from the policy set under a 2x estimated compute cap (actual test
compute can deviate).

## Results

Standalone initial accuracy: 72.54%. Standalone fallback accuracy: uniform
50.08%, same-width independent 71.70%, larger independent 75.24%.

At 25% deferral using raw task confidence for all three alternatives:

| Fallback | End-to-end accuracy | Gain vs no fallback | Relative estimated MACs |
|---|---:|---:|---:|
| Uniform | 72.52% | -0.02 pp | 1.047x |
| Same-width independent | 74.00% | +1.46 pp | 1.250x |
| Larger independent | 74.74% | +2.20 pp | 2.848x |

The same-width independent cascade improves on the initial model in all
five seeds (paired gain +1.46 ± 0.96 pp sample SD). The larger model gains
+2.20 ± 0.70 pp across five seeds, but uses almost 2.85x estimated compute.

At approximately 1.25x matched estimated MACs, the same-width model can
defer 25% of cases; the larger model can defer only 3.3%. Raw confidence
then yields 74.00% versus 72.66%, respectively. At approximately 2x estimated
MACs, the larger model can defer 13.5%, yielding 73.74% with raw confidence
and 73.90% with the learned utility head. Do not interpret differences
between these exploratory budget points as a globally optimized frontier.

For a deployable threshold selected on the policy partition (nominal 2x cap),
the same-width cascade with the task-error head reaches 74.02% at 1.344x
actual estimated MACs, averaging +1.48 ± 1.04 pp over the initial pass
(all five seeds positive). The larger model's utility head reaches 73.50%
at 1.691x. The learned heads' small advantages over simple confidence at
some points are not established by this sample.

The initial model is more accurate than the same-width independent model
alone; gains arise because errors are complementary and the gate selects
which predictions to replace. At 25% raw-confidence deferral, the same-width
fallback fixes 23.0 and harms 8.4 examples per 1,000 on average. The larger
fallback fixes 26.6 and harms 4.6 but is much more expensive.

![Accuracy versus deferral and estimated compute](../assets/strong_fallback.png)

## Interpretation

Separate training helps construct a useful fallback. In this controlled
synthetic setting a less accurate independent model can still improve
the cascade, and a larger model is not necessarily the best choice at a
fixed compute budget. The result is promising, but the gains are modest,
the task is synthetic, five seeds share one test split, and estimated MACs
are not latency. The stronger generalist also adds resident parameters and
potential memory cost. Future work should use fresh data, real models and
measured end-to-end latency/energy. Avoid tuning on this final test set.

Reproduce:

```bash
OMP_NUM_THREADS=1 python -m experiments.strong_fallback --seeds 5 --epochs 20
python -m experiments.plot_strong_fallback
python -m pytest -q
```

[Per-seed metrics and controls](../results/strong_fallback.json).
