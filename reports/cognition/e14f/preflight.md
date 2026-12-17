# 14F v2 · Portable implementation preflight

**2026-12-17 UTC · CPU checks only.** All 128 targeted tests passed in the research checkout (37.37 s) and again from clean Git archives (38.65 s), with identical source digests. This is not an experimental result or an execution freeze. No proposed training job or held-out score claim was launched. The historical archive and the reserved test panel were not used. The v2 planner still reproduced the prior plan byte for byte.

[Protocol](../../../docs/experiments/cognition-e14f.md) · [Runner contract and reproduction command](../../../docs/experiments/cognition-e14f-runner.md) · [Earlier data audit](README.md)

| Check | Evidence |
|---|---|
| Fit and reload | On reduced synthetic fixtures, sparse checks, dense checks and interrupt/resume gave equal batches, training modes, RNG, optimizer and terminal parameters. The tests reject corrupted state and completed-job replay. |
| Interfaces | One miniature prefix, its S continuation and four refits ran through actual losses, terminal reloads, encoder certificates and both score scopes. All 21 paths ran with two questions per one-hop world and four elsewhere. This fixture uses two synthetic worlds per task, **not** the acceptance panel. |
| Offline reduction | A separate fabricated ledger used all 30 job identities, 110 saves, 245 checks, ten certificates and ten claims at full mask widths. It produced all 32 swap cells and 160 parent-level cells. The suite checks exact integer boundaries and the precedence of invalid evidence, weak incumbents, failed manufacture and failed integration. |
| Fail-closed behavior | Tests rejected changed routes, partners, checkpoints, stale certificates, invalid slot dimensions, altered masks, duplicate claims and incomplete evidence. The public worker entry points rejected dispatch without a trusted manifest pin. |

**Reproduction metadata.** Research `695ab6f58f67c1fb69e6007df914213684190312`, software `f90a4261c8c8f9723967ab5fec7432af5340a151`, runner source digest `7b6c92b5034e13e482bbe6120ba2b727c62bb65fecab2b3f326f14cfd4c5f8cb`. Linux x86-64, Intel i9-10900KF, single-threaded CPU, CPython 3.13.18, Torch 2.16.0+cpu, transformers 5.24.1. Synthetic integration fixture: RNG 422, model seeds 990 and 992–995, batch 16, four prefix updates, eight S updates and four routed updates per replacement. Cadence fixtures use synthetic data seeds 314 and 42 with short clocks; the isolated local-certificate fixture uses seed 998. No quality-driven retries.

**Remaining gates.** Verify the durable controller, storage/recovery and independent shutdown monitor separately. Review inventory coverage and experiment acceptance rules, freeze the exact package, and obtain new compute authorization. CPU equivalence does not measure T4 runtime or prove GPU recovery. No change to MS2.
