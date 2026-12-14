# Latent core research protocol

**Status: Research Milestone 1 evidence available; comparative research ongoing.**
The functioning modular prototype completed three research seeds and their
intervention evaluations. See the [milestone summary](https://github.com/AtA-Systems/trashpanda/wiki/COG-MS-001-Results),
[engineering audit](../implementation/cognition-milestone-1-audit.md), and
[machine-readable status](../../reports/cognition/status.json).
Matched causal-LM baselines, cross-seed uncertainty and full FLOPs accounting
remain outstanding; PR #79 remains draft and is not ready for `main`.

The original numerical targets below are preserved as **historical, provisional
heuristics**, not validated benchmarks or milestone acceptance criteria. In
particular, 80% was an arbitrary LLM-proposed starting point, not calibrated
against a baseline. An unmet target is not architectural disproof and does not
block closure of verified engineering deliverables. Do not retroactively change
results or call an unmet historical target met. Ground future comparisons and
any new targets in explicit baselines and freeze new plans before new runs.
The original CPU plan below was amended for the actual GPU execution in the
[Colab plan](latent-core-colab.md); the three original seed reports remain unchanged.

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

## Follow-on comparative preregistration

The [comparison amendment](latent-core-comparisons.md) and
[frozen comparison plan](../../reports/cognition/comparison-plan.json) define the
native-LM retrieval/no-retrieval controls, parameter and observed wall-clock
budgets, source hashes, mandatory CUDA/Drive preflight, sampled dense/attention
FLOPs accounting and separate world-grouped/between-seed uncertainty. This plan
was made after the M1 modular outcomes were known but before baseline training;
it does not retroactively preregister the initial study or alter its results.
The study remains open until execution and comparative evidence are verified.
