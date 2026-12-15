# COG-EXP-013B2 · A structured baseline for language integration

[Publication issue](https://github.com/AtA-Systems/trashpanda/issues/95) · [Findings](https://github.com/AtA-Systems/trashpanda/wiki/COG-EXP-013B2) · [Original 13B](../query-roles/) · [Training protocol](../../../docs/experiments/cognition-query-roles-redo.md) · [Fixed-budget protocol](../../../docs/experiments/cognition-query-roles-fixed.md)

**Decision for COG-MS-002:** use the competent 256-wide structured system as the control for learned language interfaces. This does not demonstrate language integration, independent replacement, or general traversal. These are synthetic structured inputs and symbolic generated outputs.

## Training: inconclusive under the stopping rule

Unlike the 400-update M1-based comparison, both arms started from matched fresh weights, including trainable Anchor projections, positional coverage and decoder supervision. No single change is isolated by comparison with the old experiment. Mixed keeps the query with the facts; separate moves it to the second bank. Both receive the same information and masks. The 1,703,426-parameter core runs eight steps. The optimizer inventory is 2,907,730 parameters per fit, not a count of nonzero gradients. Seeds 13100–13102 share the same stream; test/validation/train seeds are 13020/13021/13022. Training may repeat lookup and one-hop facts across batches but never overlaps held-out facts. Two-hop training worlds are unique.

![All 40 validation rounds, by seed and layout](validation-curves.png)

Mixed learned earlier: at 2,000 updates, paired early/late validation was 62.2/62.5% versus 0.3/0.0%. At 10,000, it was 97.92/98.96% versus 99.74/99.48%. Both controls reached 100% at the endpoint, and all six fits passed the three-check accuracy requirement then. Only four passed the loss rule: mixed 13100 and 13101 had ranges 0.06580 and 0.05615, above 0.05. **No common window passed both requirements.** Training never invoked its gated test. The terminal checkpoints were not selected as best fits.

## Separately authorized fixed-budget evaluation

After reviewing validation, we froze a separate evaluation of all six 10,000-update fits before scoring the untouched test once. This is *not* a comparison at convergence. Each group has 128 new base worlds; count a success only if both questions are answered correctly. Effects in percentage points are separate minus mixed, computed before rounding. The descriptive 95% normal intervals average seeds within world, condition on these fits and have no multiplicity correction.

| Group | Mixed | Separate | Difference [95% interval] | Differences by paired seed, in order |
|---|---:|---:|---:|---|
| Variables | 100% | 100% | 0 [0, 0] | 0, 0, 0 |
| One hop | 100% | 100% | 0 [0, 0] | 0, 0, 0 |
| **Two hops, early** | 98.96% | 99.74% | +0.78 [−0.36, +1.92] | 0, +0.78, +1.56 |
| **Two hops, late** | 98.18% | 99.74% | +1.56 [+0.14, +2.99] | +2.34, +2.34, 0 |
| Three hops, early | 40.89% | 39.32% | −1.56 [−8.69, +5.57] | +5.47, +17.97, −28.13 |
| Three hops, late | 47.66% | 44.53% | −3.13 [−10.13, +3.88] | −4.69, +25.78, −30.47 |

Only the late two-hop contrast excludes zero. Both layouts handle unfamiliar two-hop label combinations. Requiring both questions plus the relevant and irrelevant fact edits yields 98.70/96.88% (mixed early/late) and 99.74/99.74% (separate). Neither layout reliably transfers to the longer graphs. Length, graph size, prefix and path-field usage change together. The state classifier was not supervised on third graph hops; weak third-step readout cannot identify a failed mechanism. Do not infer a universal layout advantage, an optimal width, or a need to scale from this study.

[Predictions](fixed/predictions.json) follow seed → layout → world → A/B/relevant/irrelevant. Each of 18,432 outputs includes the decoded answer and eight state readouts. [Summary](fixed/summary.json) includes per-seed breakdowns, exhaustion, sensitivity, interventions and hop diagnostics. [Plan](fixed/plan.json) binds the parent, all six seals and test identity. [Receipt](fixed/complete.json) binds all three files.

## Execution and replay

2026-12-15 UTC, Colab Tesla T4, 15,637,086,208 bytes, FP32, Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0. An interrupted CPU start was discarded before the first validation; no parameters were reused. Failed A100 requests consumed time within the first two-hour ceiling. The T4 trials verified a saved optimizer boundary by next-update replay. Each extension was separately authorized **after** validation inspection, retained prior points and restored optimizer/model state. The time field on each curve row is cumulative within its session, not across resumes. Each plan records the actual worker allowance after setup. No credential, machine launcher or model binary is required to audit results.

| Boundary | Authorized ceiling | Worker elapsed | Archived sources at that stage |
|---|---:|---:|---|
| [4,500](4500/) | 2 h including allocation attempts | 5,552 s | [552bfb5](https://github.com/AtA-Systems/trashpanda-research/tree/552bfb55a64fa478be18437fd3f30bef04e2f69c) |
| [7,000](7000/) | +1 h | 2,902 s | [28d0603](https://github.com/AtA-Systems/trashpanda-research/tree/28d060337d580248972e52a5f933f348a56166c6) |
| [10,000](10000/) | +2 h | 3,400 s | [bd8ba2c](https://github.com/AtA-Systems/trashpanda-research/tree/bd8ba2c94b4352a8f5471e39c1890a6f3523ab95) |
| [Fixed evaluation](fixed/) | separate 30 min | 108 s | [Evaluator](../../../scripts/evaluate_roles_fixed.py) |

This is a retrospective publication, not a claim of public preregistration. The plans' revision `c4a125656dbeb266e1bd362a24ace323db4d12f3` identifies the checkout base; additional study files were uncommitted at execution. The archival commits above preserve their stage-specific bytes from the run bundles. Software submodule: `f90a4261c8c8f9723967ab5fec7432af5340a151`. The hash chains link the three training receipts and evaluation. Earlier protocol hashes refer to the corresponding earlier commit, not the final amended document.

From a [recursive research checkout](../../../README.md) with upstream test dependencies:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src:. python -m pytest -q tests/test_roles_redo_publication.py
```

This regenerates the splits, checks all 40 windows, replays stored predictions and independently recomputes paired effects without model inference. `tests/test_redo_data.py` and `tests/test_roles_redo.py` cover disjointness, instrumentation and small recovery fixtures. Fresh training uses the protocol commands; exact sealed inference needs the original private checkpoint files. Do not replace these published outputs with new runs.
