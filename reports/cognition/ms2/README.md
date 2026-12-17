# COG-MS-002 · Integrated bilingual proof of concept

**17 December 2026 UTC · Complete by a scoped engineering decision.** One frozen reasoning core generated multi-task answers through independently trained English and Spanish interfaces. Individual encoders and decoders could be replaced without retraining their partners. **Not every replacement worked.** The result concerns familiar templates on the tested symbolic tasks, not natural-language generality, dependable first-attempt manufacture or a universal cost advantage.

[Milestone](https://github.com/AtA-Systems/trashpanda/milestone/2) · [Decision record](https://github.com/AtA-Systems/trashpanda/wiki/COG-J-032) · [Results](https://github.com/AtA-Systems/trashpanda/wiki/COG-MS-002-Results) · [Roadmap](https://github.com/AtA-Systems/trashpanda/wiki/Cognition-Roadmap)

## Why close despite failed gates?

The milestone asked for integrated multi-task generation, a comparison of training strategies and a minimal single-component replacement check. It reserved repeated refits and double swaps for M3. The later [14F protocol](../../../docs/experiments/cognition-e14f.md) imposed a **stronger** decision rule: every first attempt had to pass. It failed and left MS2 open at that time. This subsequent review explicitly accepts the narrower demonstration of capability, **not** that stronger reliability claim. It is a change to the milestone disposition after review, not a retrospective change in any experiment. The decision stands even if 14H is excluded entirely.

| Evidence | What it establishes | What it does not establish |
|---|---|---|
| [12](../interface-fidelity/) → [13D](../d13/) | Localized an interface gap and demonstrated integrated frozen-core performance on the familiar wording. | Alternate wording failed. No claim of unrestricted bilingual understanding. |
| [14A](../e14a/calibration.md) → [14B/C](../e14pc/) | Separate training passed the matched-compute engineering gates but failed the matched-exposure gates. | Formal comparisons were inconclusive at both endpoints. Compute and presentations are different constraints. |
| [14D](../e14pc/#14d--where-replacement-failed) | Successful single swaps across roles with unchanged partners, alongside two Spanish encoder failures. | **Replacement criterion failed.** Not uniform compatibility. |
| [14E](../e14e/) | Validation interventions implicated the fact-slot payload; 131/150 fresh refits certified, and those 131 stayed within integration limits. | An enriched challenge set and familiar validation do not estimate deployment reliability. |
| [14F](../e14f/results.md) | On the new panel 40,820/40,960 paired swap outcomes were correct and 156/160 individual cells passed. All attempts included. | **FAIL.** 9/10 encoder certificates. One English encoder broke four individual limits. One-hop measured retention; many lookup edits had prior exposure. |
| [14G G1](../e14g/) and [G2](../e14g/repair.md) | Payload substitution recovered 332/332 original validation breaks with two new errors. The same local screen distinguished the three known failures from 17 other encoders. | Oracle substitution is not a learned repair. **No qualifying short repair:** 0/9 challenge treatments succeeded; 9/9 healthy stress treatments passed. |
| [14H](../e14h/) | Longer full-encoder training was promising on these three selected failures. An independent CPU audit found no changed certificate decisions. | **Invalid for formal advancement:** terminal screen replay was not bit-exact in 15/15 runs. No method nominated. No fresh confirmation. |

## Reproducibility and custody

Each linked result records its own inputs, seeds, budget, hardware, recovery decisions and limitations. Source snapshots: [14E](https://github.com/AtA-Systems/trashpanda-research/tree/55c1024f51f7f9e1b164e39f5d49fffd117469e5), [14F](https://github.com/AtA-Systems/trashpanda-research/tree/e3e6b75d011c639c95200a5d6ab6b49419c9c151), [14G G1](https://github.com/AtA-Systems/trashpanda-research/tree/d1002a0ed0cc851e5b9340f5790ffb446fa7d68d), [G2](https://github.com/AtA-Systems/trashpanda-research/tree/2fc0dd519748632f5c25f43c3930a41a0660b833), [14H](https://github.com/AtA-Systems/trashpanda-research/tree/ea844d8bcc558b6aa6ab9f96367afbd1cfd2674d). Pinned [software](https://github.com/AtA-Systems/trashpanda/tree/f90a4261c8c8f9723967ab5fec7432af5340a151). Pre-run plans and authorization language are historical snapshots; they confer no new permission.

The 14E–H release includes protocols, portable study code, tests, aggregate measurements and the 14H discrepancy diagnosis. It omits private membership lists, examples, answers, per-world masks, model checkpoints, credentials and provider tooling. Public arithmetic checks are **not** a replay of withheld predictions. Do not regenerate or rescore historical panels, repeat the one-use export, or replace missing inputs with an empty exclusion set.

From a recursive checkout with the study dependencies installed:

```sh
export PYTHONPATH=src:. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
python -m pytest -q tests/test_e14e*.py tests/test_e14f*.py tests/test_e14g*.py tests/test_e14h*.py tests/test_ms2_release.py
```

## Deferred

Prospective reliability, adaptive stopping and broader partner combinations remain open. Any future confirmation needs a new decision contract, all attempts and cost counted, new seeds and an exposure audit including 14F. Keep [localized-slot mechanisms](../../../docs/experiments/cognition-localized-slot-failure.md) separate from data diversity versus repetition. Nothing in this decision launches M3 or authorizes more compute.
