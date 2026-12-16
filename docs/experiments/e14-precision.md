# 14A · Offline precision stress test

**Synthetic design sensitivity only. No validation variance has been measured.** This is not a freeze, a test analysis or compute approval. Five blocks are a design floor, not a precision recommendation. Neither candidate interval earns a 95% simultaneous coverage claim here.

## Reproduce

From the research checkout, with NumPy and pytest installed (substitute your interpreter as needed):

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:.
python -m pytest -q tests/test_e14_precision.py
/usr/bin/time -v python -m scripts.e14_precision
```

The only study output is JSON on stdout; compare [the recorded study](../../reports/cognition/e14a/precision-synthetic.json). No model imports, manifest, checkpoints, network or training. Root seed 14914 for the worked example; each grid row records its own seed, with separate panel and resampling streams. Preserve NumPy version and chunk size 128 for replay. Timing and RSS are external to the deterministic JSON.

## What is simulated

For each arm and direction a world yields two nested binary successes: paired A+B and all-four including edits. A shared uniform below the relevant rate gives success. Directions come in two identical pairs, independent between pairs. World uniforms persist across blocks, and each comparator copies S's uniform with probability 1/2, otherwise using its own. Block shocks are independent symmetric signs per comparator, shared across metrics, tasks and budgets. The worked C/P pair also shares half its world profiles in expectation. These dependencies are illustrative, not fitted. No pairing of model weights is assumed.

Average directions before resampling; average worlds within early and late branching tasks, then tasks and blocks equally. Order: J−S, M−S, M+−S, each paired then all-four, in percentage points (pp). The six true differences are known from the rates. Baseline S is 95.5/91.5%; comparators have the same expectation with ±2 or ±4 pp shocks, or start exactly at the +2/+3 margins with ±2 pp shocks. These are population SDs of latent paired differences, not empirical panel SDs. Ceiling uses 99.9/99.8%, identical uses 100/100%. Rare failure starts perfect or at 99/98% and subtracts 80 pp from S on 4% of blocks (true gaps +3.2 pp; probability of missing every collapse in five blocks is 0.96⁵ ≈ 82%). No other shocks in these four scenarios.

Compare upper ≤ margin (competitive), lower > margin (inferior), otherwise inconclusive, without rounding. Report six-way passes, additionally gated by S ≥95/90% branching averages, and any inferior, unresolved or falsely competitive contrast. These events can overlap. **Not a full reference decision:** form, task × direction safeguards, controls and missing-run gates are not modeled. A floor miss is not inferiority. C primary and P secondary have separate families, never pooled.

## Intervals and fallback

For n blocks and w worlds per task, estimate variance as sample variance of block means divided by n **plus** the sum of the two within-task sample variances of seed-averaged world scores divided by 4w. This can double-count interaction variance and does not guarantee conservative tails. The worked example reports individual blocks, block SD, leave-one-block-out means and conditional world-only SEs (analytic and resampled with blocks fixed).

* **Bonferroni t:** multiply SE by the t quantile at 1−.05/12 with n−1 df. This is a heuristic with estimated crossed variance and nonnormal block effects. With only seed variation and 2 pp SD, ordinary vs adjusted half-widths at n=5 are 2.48 vs 4.34 pp; adjusted widths at 10/20/40 are 2.13/1.32/0.88 pp. Double these at 4 pp SD. This arithmetic is not power.
* **Crossed max-t:** independently draw n whole blocks and w worlds per task with replacement. Use the same multiplicities across every path, metric and budget. Recompute both variance components per draw. For each endpoint take the 95th percentile (nearest rank) of the maximum absolute centered studentized deviation over six contrasts, multiplying original SEs by that common critical value. Undefined draw statistics count as infinity, not zero. Original zero SE anywhere or a nonfinite critical value sends the whole endpoint to fallback (Bonferroni also falls back for zero SE). No retry or dropping contrasts.
* **Bounded fallback:** under independent seed blocks and independent worlds within and across tasks, independent of seeds, changing one block or world can move a mean by at most 200/n or 100/w pp respectively. McDiarmid's two tails and a union bound give half-width `sqrt((40000/n + 20000/w) log(12/.05) / 2)`. Intersect with [−100,100]; grid widths are before clipping. This stand-alone rule is valid under those assumptions, not a proof for a data-dependent hybrid. At 5 × 256 it gives 148.78 pp and is effectively uninformative. Zero observed discordance cannot establish competitiveness. If independence is unjustified (e.g. coupled finite-support exclusions), withhold the claim rather than assert coverage.

## Coverage and feasibility

Each row uses 300 independent panels; coverage requires all six true gaps inside the same family's intervals. JSON includes pointwise Wilson 95% Monte Carlo intervals, not joint guarantees across scenarios. At 5 × 256 use 399 bootstrap draws per simulated panel for screening. The worked example alone uses **50,000** draws. More draws stabilize quantiles, not the number of independent training blocks. The other grid rows (5 × 128, 10 and 20 × 256) screen t and bounded intervals only. No extrapolation to validated 50k coverage.

Observed families covered out of 300 at five blocks, 256 worlds **per task**:

| Scenario | Bonferroni t with guard | Max-t with guard | Max-t fallback count |
|---|---:|---:|---:|
| 2 pp SD | 298 | 272 | 0 |
| 4 pp SD | 272 | 273 | 0 |
| At margins | 297 | 268 | 0 |
| Near ceiling | 300 | 300 | 300 |
| Identical | 300 | 300 | 300 |
| Rare failure, otherwise perfect | 300 | 300 | 300 |
| Rare failure with ordinary errors | 57 | 60 | 4 |

At 4 pp SD the max-t coverage estimate is 91.0% (MC interval 87.2–93.7%). The noisy rare-failure case produced at least one false competitive call in 240/300 max-t panels: detecting zero discordance alone is not enough. The stand-alone bounded method covered every simulated family but provided no useful discrimination here. In the 50k example all six contrasts were inconclusive at each budget; C paired J−S was +0.35 pp [−4.11, +4.81] by candidate max-t. Even at 20 × 256 the guarded t six-pass rate was only 8% at 2 pp SD and 1.7% at 4 pp SD with zero true gaps.

**Planning consequence:** retain 256 worlds/task as the proposed panel for costing, compare at least 5/10/20 blocks, and do not lock a count from these fixtures. Before confirmation, obtain independent validation-only paired variation, revisit rare failures and world dependence, and recheck candidate coverage at the intended draw budget. Unless a narrower rule is justified before freeze, use the stand-alone bounded fallback under its assumptions and explicitly accept likely inconclusiveness, or revise scope. Never switch methods after inspecting test results.

Full run on Intel Core i9-10900KF, one thread, Python 3.12.3 / NumPy 2.5.5: 43.83 s wall, 55,784 KiB peak RSS (Linux `/usr/bin/time -v`). This measures CPU planning cost only.

## Validation variation after a complete 14A sweep

`python -m scripts.e14_variation 64 terminals.json` (use 16 if selected) expects a JSON list of the 30 text trials from `e14_plan.jobs(size)` excluding the two prefixes. Each record has `trial` (canonical job), `pools` (common SHA-256 of the verified training/validation bundle), and `terminal` (last validation history entry with `step`, branching counts and all cells). Supply only verified receipts: the caller must authenticate the bundle, step histories and checkpoint identities. Masks alone cannot establish the identity or ordering of the worlds. Never substitute a screen, an earlier snapshot, a partial grid or test predictions.

The extractor checks all tasks, directions, masks and aggregates, including controls and J0, before applying the frozen `select` rule. `extract` returns the array and selection. Array axes: two tuning seeds × early/late × 128 common worlds × one calibration endpoint × six `e14_precision.LABELS` contrasts. Bit zero is world zero. Differences are X minus S in percentage points, averaging four directions **within** each world. The CLI reports each seed, the mean, sample SD across seeds, and world-only SE conditional on these seeds (task-stratified, using `components`).

These are descriptive sensitivities on the same validation panel used to select recipes, not independent replication. Two seeds give just one degree of freedom for the SD. Zero observed variation does not exclude rare failures. No confidence bounds, decisions or confirmatory block counts are inferred here. Keep the conservative scenarios above. Synthetic checks: `python -m pytest -q tests/test_e14_variation.py tests/test_e14_precision.py`.
