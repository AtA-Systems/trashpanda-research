# 14F v2 · CPU feasibility audit

**Subsequent execution: [verified failure](results.md).** This page preserves the pre-run reservation record. [Aggregate outcomes](results.json) · [MS2 scope](../ms2/).

**2026-12-17 UTC · Data gate: feasible.** The sampler filled all four tasks without changing seed, exposure policy, task arity or denominator. This is a reservation commitment, not an execution freeze, a trained model result or an MS2 decision. [Protocol](../../../docs/experiments/cognition-e14f.md) · [Aggregate commitments](reservation.json) · [Audit](../../../scripts/e14f_audit.py) · [Independent checker](../../../scripts/e14f_check.py)

| Task | Accepted / proposals | Questions | Pre-13D training exposure: base / relevant / irrelevant |
|---|---:|---:|---:|
| One-hop | 256 / 1,387 | 512 | 256 / — / — |
| Early branching | 256 / 259 | 1,024 | 0 / 0 / 0 |
| Late branching | 256 / 257 | 1,024 | 0 / 0 / 0 |
| Variable lookup | 256 / 37,623 | 1,024 | 0 / 244 / 234 |

The 1,024 worlds use **2,560 distinct canonical facts**, with no collisions against the 124,157 prohibited identities. The separate pre-13D training exposure set is not a blanket exclusion. Both branching tasks are unseen on all three fact roles. All lookup bases are unseen, but 224 lookup quartets have both edits exposed, 20 relevant-only, 10 irrelevant-only and just two neither. Keep all 256 in the denominator; do not characterize lookup all-four as wholly novel. Every one-hop base was historically trained: **retention only**. No 14F training or validation fact appears in any role. EN and ES grammar round trips passed with no unknown tokens, maximum 32 input and six target tokens. No model inference or quality scoring occurred.

## Chain of custody

- The separately authorized, single-use custodian process ran with isolated standard-library Python. It read the existing historical archive once, verified its compressed digest against the common commitment in the 55 published 14B–D score envelopes and verified all four ordered [v2.1 commitments](../e14a/support-v2.1.json). It exported only a sorted set of 3,072 unique canonical SHA-256 fact IDs. No questions, answers, order, exposure flags or predictions were exported. The old panel was neither regenerated nor rescored. Permission for that export is consumed; **do not repeat it**.
- Through 13D the three inventory counts and hashes matched the published record: 17,533 historical evaluation/calibration IDs, 16,896 13D IDs and 76,243 training exposure IDs. The historical export plus 86,656 identities from the verified non-test bundle account for all 89,728 14A reservations. The 14A calibration ledger, 14B–D seal and local 14E base record name that same non-test bundle; 14E used validation, not a new test. Synthetic throughput/parity fixtures without task scoring or retained weights are not study splits. This audit covers the recorded studies; recheck intervening work and obtain study-inventory sign-off before freeze.
- The private merged ledger was read back and checked against the set digests, including membership of every exported ID. File SHA-256: `661273bf360ace965e0a7748bdfd6475298a1b0f2b9a23cae5c6b682e28def43`. The domains are small: keep even the opaque membership lists private, outside repositories and fit-worker bundles.
- The 14F sampler and independent checker received no old panel. The checker independently canonicalized facts and checked A/B semantics, exact edits, label residues, topology, split eligibility and uniqueness. Accepted rows existed in memory only. Per-task ordered commitments and exposure digests are in `reservation.json`; that report contains no membership lists or examples.

## Reproduction and scope

Design `660892846a9cdab636f76971ca005967612426b8`, audit source `65fc1f37b4bbe5defafc5105fdf117ea3068a400`, software `f90a4261c8c8f9723967ab5fec7432af5340a151`. Linux CPU, CPython 3.13.18, Torch 2.16.0+cpu for tokenization, one thread. No accelerator requested. Per-task RNG strings `14F:17200:<task>`, proposal ceiling 1,000,000 per task. Fixed reservation digest `ac9a9d2e97192ef7002e46cf1cbc2139978dd9272accff88885119f2991e280e` covers the `reservation` object; bind the complete report and its ledger provenance as well as the plan in any later freeze.

Three separate processes with `PYTHONHASHSEED` 101, 912 and 304 produced byte-identical aggregate JSON (SHA-256 `9db9b3e2771b994e88bba5fea5508e258f524bfd49d52ef3afbe6ee335d7baa0`). The first pass used the initial equivalent checker; the last pass ran from clean Git archives with just the non-test bundle and ID projection as extra inputs. No parameter changes, replenishment or scoring retries.

From a recursive checkout, **only** custodians with the existing approved ID projection and non-test training/validation bundle can replay membership. No historical panel is needed. With missing or changed inputs, stop; never substitute an empty ledger or invoke historical preparation.

```sh
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m scripts.e14f_audit --pools "$NONTEST_POOLS" --legacy-ids "$APPROVED_IDS" > audit.json
cmp audit.json reports/cognition/e14f/reservation.json
```

The synthetic and metadata checks need no private data: `python -m pytest -q tests/test_e14f*.py tests/test_e14e*.py tests/test_e14_d_decision.py tests/test_e14_swap.py`. They do not authorize or implement training, scoring or milestone closure.
