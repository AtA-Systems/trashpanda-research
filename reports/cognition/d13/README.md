# COG-EXP-013D · Familiar wording passes; changing clause order breaks integration

[Milestone 2 issue](https://github.com/AtA-Systems/trashpanda/issues/97) · [Frozen protocol](https://github.com/AtA-Systems/trashpanda-research/blob/79619a2e654c1f583ffd21843974a356fcb21bc4/docs/experiments/cognition-d13.md) · [Wiki](https://github.com/AtA-Systems/trashpanda/wiki/COG-EXP-013D) · [Full matrix and contrasts](matrix.md) · [Slot diagnostics](masks.md)

**Decision: propose 13E on the controlled grammar.** Independently trained English and Spanish interfaces preserved the capabilities across the three frozen 13B2 systems well enough to pass the prespecified **seed-average** test. This does not establish interchangeability, open-ended translation or robustness to changes in wording.

## Primary: both questions correct, Template 0

Each cell averages three fits over the same 256 held-out base worlds per task. S is structured input; Ref is the original symbolic decoder. Percentages are rounded only for display.

| Task | S→Ref | S→EN | S→ES | EN→Ref | EN→EN | EN→ES | ES→Ref | ES→EN | ES→ES |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Lookup | 100 | 100 | 100 | 100 | 100 | 100 | 99.87 | 100 | 100 |
| One hop | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| Two hops, early | 99.48 | 99.22 | 99.48 | 98.70 | 98.57 | 98.44 | 99.35 | 99.35 | 99.48 |
| Two hops, late | 99.48 | 99.35 | 99.35 | 97.79 | 97.79 | 97.66 | 99.48 | 99.35 | 99.48 |

- Minimum reference 99.48% (required 97%). Largest composed loss **1.82 percentage points** (allowed 5), late EN→ES, descriptive paired 95% interval [0.82, 2.82]. Largest cross-language penalty **0.13 points** (allowed 2), interval [−0.12, 0.39]. Fresh form fidelity 100% (required 99%); no primary exhaustion. Every fresh decoder also scored 16/16 on ideal answer slots, outside this matrix. All hashes unchanged.
- Seed variation matters. Late EN→ES was 93.75%, 99.61%, 99.61% for 13100–13102 versus 99.22%, 99.61%, 99.61% structured. The first seed alone would exceed five points of loss. The largest gap was already mostly present with the original decoder (EN→Ref 97.79% aggregate). Changing output language added little. This is not evidence of an intrinsic English disadvantage.
- On the four composed paths, requiring A, B and both edits gave 97.27–100%. The 1,024 test bases avoid both historical training and scored worlds. Historical training included 497/512 one-hop edits because of finite support; none was previously scored. Do not interpret that edit slice as entirely novel. Training pools were disjoint by canonical facts, not just by question.

## Secondary: same worlds, Template 1

Changing the clause order and omitting the leading task noun in the upstream alternative rendering reduced composed paired scores to **0–5.34%**. This diagnostic was never a gate. It changes several surface cues at once, so it cannot isolate clause order alone. Neither rendering had unknown tokens. [Paired drops by task and language](matrix.md) include the original decoder, which also failed on changed wording.

All primary masks were exact. Under Template 1, one-hop mask accuracy was 0% in English and 0.03% in Spanish, with five forced-valid fallbacks in Spanish. Yet Spanish lookup masks were still 100% exact while ES→Ref paired accuracy fell from 99.87% to 2.08%; fact-slot MSE rose from 0.000502 to 0.724181. Mask errors alone cannot explain the collapse. Even well-formed outputs can be wrong. The evidence points to wording-sensitive encoding; it does not establish that the latent contract or core needs replacement.

## Execution and audit

2026-12-15 UTC, 22:26:28 allocation clock start to 22:43:27 release (~17 min of the authorized four hours). One Tesla T4, 15,637,086,208 bytes, PyTorch 2.14.1+cu130, CUDA 13.0, Python 3.13.18, FP32. Research `79619a2e654c1f583ffd21843974a356fcb21bc4`, software `f90a4261c8c8f9723967ab5fec7432af5340a151`. Isolated pilot passed verified transfer, restore and next-update replay. No restart, extension or test repeat. All three terminal bundles were reloaded and backed up before scoring. The 12 fits completed 36,000 updates with 144 validation records. All six encoders decreased from 0.62–0.68 at step 250 to 0.0013–0.0057 at step 5000. Five improved over the last interval. This was fixed-budget evaluation, not a convergence claim.

[Plan](plan.json) · [Curves and generated calibration answers](curves.json) · [Pre-test seals](seals.json) · [After](after.json) · [Receipt](complete.json) · [Summary, all intervals and seed spreads](summary.json) · [46,080 quartet predictions](predictions.json.gz) · [49,152 encoder records](diagnostics.json.gz). Intervals average seeds within matched world, are conditional on these fits and have no multiplicity correction. The 184,320 individual predictions include structured paths once and the six text-input paths on both renderings.

Offline from a recursive research checkout with upstream test dependencies (no model files or GPU):

```sh
export PYTHONPATH=src:. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_d13_*.py
# Or replay only the published evidence and render the tables:
python -m scripts.verify_d13
python -m scripts.d13_tables
```

Replay regenerates worlds, checks receipts and seal equality, parses every output, recomputes decisions and checks masks. It does not rerun inference or independently reconstruct weights. New fitting requires the private parent bundles and a separate authorization.
