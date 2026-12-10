# Latent core research protocol

**Status: blocked for research completion.** The offline workflow supports
mechanical smoke runs. This round does not contain a matched causal-LM baseline,
a three-seed quality run, or full training FLOPs measurements. No research
threshold is marked passed. See the [machine-readable status](../../reports/cognition/status.json)
and the [execution-only tiny smoke report](../../reports/cognition/tiny-smoke.json).

## Frozen plan before research training

Use `latent-core-research` FP32 CPU, one worker, no remote weights and seeds
0, 1, 2. Prepare 3000 train, 300 validation, 300 test worlds per seed; all
translations and episodes stay in one split. Record exact resolved JSON,
generator and data identities, environment/CPU and checkpoint hashes before
any research training. The [resolved seed plans and split hashes](../../reports/cognition/research-plan.json)
were recorded without training. The stage cap is 2000 updates each for anchor, core,
EN encoder, EN decoder, ES encoder, ES decoder, retrieval, halting, replacement
encoder, replacement decoder and replacement core; total at most 66,000
updates across three seeds, excluding baselines. Batch 32, microbatch 8, AdamW
3e-4 with weight decay .01 and clip 1.0; validation and checkpoint every 100
updates. Select minimum stage-specific validation loss, earliest-update tie.
No test selection, joint language-pair tuning, or test budget adjustments.

Use `cognition evaluate --protocol research --split test` only after completed
training. `trashpanda.cognition.report.v1` includes an explicit protocol, split,
seed, scenario summaries, paired intervals and evidence status. The current
single-seed matrix covers all four directions plus structured scaffold; depths
1/2/4/8/learned; individual replacement modules; paired facts and history; no
memory, labeled oracle, wrong-world inputs/answers, shuffled retrieval, core
bypass, and decoder-only constant slots. Use semantic and raw exact match,
decode failures, depth/task strata, actual iterations/read counts, wall time
and cap exhaustion. Group paired bootstrap by world/session (seed 0, 1000
draws). An oracle run is diagnostic only. Compare parameter counts on the
actual inference paths, not by counting all bundled alternatives as active.

The still-required comparison uses the existing causal-LM architecture with the
same split worlds and text-serialized eligible retrieval records and an otherwise
identical no-retrieval variant. For the parameter comparison, target ±10% total
inference parameters; for the speed comparison use actual wall time on the
same hardware. Report unmatched budgets, all component and anchor costs,
and peak memory separately. For a documented FLOPs estimate, count multiply
and add as two operations; report attention score/value products and FFN/dense
matmuls at actual lengths, and state which elementwise/optimizer/retrieval costs
are excluded. Iteration and parameter counts are not substitutes for latency or
compute matching. Do not infer superiority without a matched comparison.

## Predeclared gates

- Task: ≥80% mean semantic accuracy on in-range held-out worlds across 3 seeds.
- Swap: ≤5 pp mean drop for each required swap and the task gate must pass.
- Memory: ≥90% post-update fact accuracy, ≥20 pp episodic benefit over absent
  history, ≥90% correct `unknown` for missing evidence.
- Adaptive: ≤2 pp accuracy drop relative to depth 8 and ≥20% fewer iterations;
  report wall-clock separately.
- Causal use: ≥20 pp degradation for relevant input and answer shuffles;
  report no-memory and bypass even if they contradict the interpretation.

Do not adjust these thresholds after seeing held-out results. Once a complete
report exists, publish each task/language/seed, all failed gates and uncertainty,
commands, configs, hardware and artifact hashes. A gate measures this controlled
system only, not general intelligence or unrestricted linguistic independence.
