# Research Milestone 1: engineering audit

[Milestone board](https://github.com/AtA-Systems/trashpanda/milestone/1) ·
[PR #79](https://github.com/AtA-Systems/trashpanda/pull/79) ·
[epic #69](https://github.com/AtA-Systems/trashpanda/issues/69) ·
[initial research evidence](https://github.com/AtA-Systems/trashpanda/wiki/COG-MS-001-Results).

## Completion policy

Milestone 1 is a functioning modular research prototype with initial three-seed
observations, not a claim of mature reasoning, architectural superiority, or
readiness for `main`. The original 80% target was an arbitrary LLM-proposed
heuristic, not a baseline-calibrated benchmark. Preserve numerical outcomes;
neither lower the old number to manufacture a pass nor require meeting it to
close verified engineering work. Other provisional targets receive the same
interpretation. New experiments require their own reviewed, frozen plans.

A child may close when its specified implementation and verification are
integrated on `feature/latent-cognitive-core`. Each closure needs a concrete
requirement/evidence mapping and a closing issue comment. A closure does **not**
mean merged to `main` or independently reviewed. This is an implementation and
executable-evidence audit; independent review remains separate. Do not drop
unfinished requirements silently or substitute a green suite for an audit.
The epic and draft integration PR stay open.

## First audited group

### #70 — latent/config/execution contracts: verified for v1

| Requirement group | Implementation and evidence |
| --- | --- |
| Versioned strict configs, schemas, example and defaults | `src/trashpanda/cognition/config.py`, `interfaces.py`, `examples/latent-core-tiny.json`; `test_resolved_config_roundtrip`, parameterized `test_invalid_config`, `test_cuda_config_is_explicit_and_roundtrips` |
| Float slot shape, boolean masks, finiteness, device, required inputs and normalization | `Slots.checked`, `Slots.normalized`, `cosine_key`; `test_slots_and_zero_keys`, core padding invariance, invalid-step regression tests |
| Identity-aware compatibility, tokenizer/language/anchor checks and declared adapters | `Manifest.compatible`, `System.manifest`, composite `cognition.json` resolved config; `test_manifest_identity_not_just_dimensions`, artifact identity validation and acceptance rejection paths |
| Bounded read/finish ordering, private state, typed proposals | `runtime.unroll`, `runtime.run_episode`, `Step`, `WriteProposal`; #72 runtime checks and `docs/implementation/cognition.md` |
| Freeze plans and explicit execution budgets | `Config.__post_init__`, stage plans and serialized config; invalid freeze/precision/budget cases and training tests |

The CPU-default contract now also explicitly allows single-device CUDA FP32,
as documented and exercised by the frozen GPU amendment. Wire version and
latent dimensions did not change. Reproduction is scoped to the tested devices;
it does not imply arbitrary accelerator/precision support.

### #71 — deterministic structured bilingual data: verified for v1

| Requirement group | Implementation and evidence |
| --- | --- |
| Three bounded task families and executable gold traces | `src/trashpanda/cognition/tasks.py`, `data.py`; the data test checks each generated row against the executor and stable field layout |
| Versioned manifests, source/config/payload identities and counts | `prepare`/`load`; same-seed byte equality, changed-seed inequality and tamper rejection |
| World/session split isolation, chronological memory, missing/stale/private evidence | Generator world grouping; data test reconstructs eligible facts/observations and verifies answers; memory tests exercise runtime scoping separately |
| Controlled English/Spanish equivalence, train vocabulary, no supervised fields in prompts | Both rendered texts parse back to the identical structured task; every rendered token is in train vocabulary; supervision keys are excluded from task input |
| Capacity rejection, train depths 1–4 and test depths through 8 | Overflow negative test and explicit depth assertions; tiny/research world counts are fixed in `prepare` and the frozen research manifests |

**Scope note:** v1 has held-out paraphrase and depth strata, but does not provide
a fully counterbalanced factorial design. #81 owns a separately versioned
counterbalanced diagnostic, preserving M1 generator/data identities. That is
a limitation on causal interpretation, not grounds to erase the delivered v1
scaffold or retroactively modify these results.

### #72 — recurrent core and bounded runtime: verified for v1 mechanics

| Requirement group | Implementation and evidence |
| --- | --- |
| Shared pre-norm recurrent block, masked attention and boundary adapters | `src/trashpanda/cognition/model.py`; parameter-count invariance across depths and replacement-width test |
| Full backpropagation at depths 1/2/4/8, finite gradients and masked-input invariance | `test_shared_core_gradients_and_padding` |
| Fresh episode state, different internal width, no core token embedding | `test_episode_reset_and_different_internal_width` checks an intervening unrelated episode cannot alter repeat execution or learned initial state |
| Finish before read, read consumed next step, no final-step read, mixed-length batch freeze and explicit exhaustion | `test_mixed_batch_finish_precedes_read_and_cap` asserts traces, read IDs and completed-example output |
| Reject invalid budgets/output tensors before external side effects | `test_invalid_depth_rejected_before_initialization`; parameterized `test_invalid_step_fails_before_external_read` covers state, answer, query, write and both control outputs |

This verifies the recurrence mechanism, not a claim that learned additional
iterations improve reasoning. #82 tracks that empirical question separately.

## Remaining engineering group: requirement-level audit

### #73 — language modules and replacement compatibility: verified for v1

| Requirement group | Implementation and executable evidence |
| --- | --- |
| Independent EN/ES modules and different-width replacements against one frozen anchor | `language.py`, `training.stage_parameters`; `test_independent_language_replacements_preserve_anchor_and_other_modules` checks disjoint parameter storage, changed active hashes, unchanged other hashes, anchor identity and adapter manifests |
| Reference field distinctions, calibration identity and fixed loss coefficients | The same test checks normalized anchors for individual changes in all six categorical fields; `cognition.json` pins the training/calibration payload in `data_payloads`, the reference weights in `anchor`, and fixed coefficients in `losses` alongside `config`; CLI boundary test asserts these records |
| Masked encoder pooling, alignment/field/token losses | `test_encoder_padding_and_anchor_field_losses_are_masked`, `test_padding_excluded_from_token_loss`; one canonical objective stack in `objectives.py` |
| Decoder consumes answer slots only, bounded deterministic decoding and local memorization | `TextDecoder.decode(answer)` has no prompt/core/memory input; existing fixed-fixture memorization test and `test_decoder_hard_cap_and_nonfinite_logits` cover repeated greedy decode, EOS, output cap, overlong targets and invalid logits |
| Identity mismatch rejection | Contract tests and artifact tokenizer/adapter tampering tests; manifests bind language, tokenizer, anchor and replacement adapter |

These are controlled-language mechanics, not generalization evidence. #81
retains frontend/alignment and counterbalanced diagnostic research.

### #74 — factual/episodic memory: verified for v1

| Requirement group | Implementation and executable evidence |
| --- | --- |
| Authoritative typed records, validity/session filters, exact masked-mean cosine ranking, deterministic ties, empty/zero results and scoped oracle | `memory.Record`/`Store`; existing scoping/rebuild test plus `test_exact_ranking_uses_masked_mean_and_oracle_still_filters_scope` |
| Fact updates do not train the model; generated records remain episodes | `test_authoritative_update_changes_retrieval_without_changing_model`; persistent commit/replay test checks kind and generated label; CLI chronological recall checks actual committed/read IDs |
| Successful completion before writes; read-only default and explicit write mode | Parameterized `test_runtime_only_commits_after_success` covers budget exhaustion, decode exhaustion, read-only and successful write policies |
| Transaction rollback, replay conflict/lost acknowledgement, index rebuild/mismatch | `test_failed_update_and_rebuild_are_atomic`, `test_persistent_commit_replay_after_lost_ack_and_invalid_batch`, existing snapshot/rebuild test, CLI commit-boundary tests |
| Snapshot schema, hash and replay-reference consistency | New restore regressions reject cross-session/fact references, duplicate/gapped ordinals, malformed records/containers and extra fields while leaving the target unchanged |
| Privacy/dependencies and training-only retrieval supervision | Private snapshots cannot be embedded by the synthetic flag; external dependencies remain explicit. `training.objective` derives contrastive positives/negatives from its supplied train rows; real top-k selection remains nondifferentiable. Oracle evaluation is separately named, not a deployable result |

**Root-cause correction:** a matching snapshot hash and referenced record ID
did not previously guarantee that a write referenced an episode in its own
session. Restoration now validates schema and semantic references within the
transaction, including unique contiguous integer ordinals. Record validation
also rejects malformed/self-referential supersession IDs. Valid v1 snapshots
are unchanged. Learned read activation/evidence use remains #80.

### #75 — staged training: verified for v1

| Requirement group | Implementation and executable evidence |
| --- | --- |
| All 11 stage/module freeze plans and bounded updates | `test_each_update_obeys_freeze_plan_and_counters`, independent language/replacement hashes, serialized stage transition checks in CLI tests |
| Canonical optimizer/accumulation/finite-check/signal/RNG helpers | `training.py` reuses `train.backward_microbatch`, `train.commit_optimizer_update`, `train._BoundarySignal` and checkpoint RNG helpers; no second controller was introduced; existing LM/recovery tests remain in full-suite verification |
| Actual work counters and accumulation equivalence | `test_work_counters_and_stage_ceiling` checks per-microbatch work totals and nonpadding language-token counts; existing split-versus-unsplit batch test uses `rtol=2e-5, atol=5e-7` |
| Selection uses validation only, earliest tie wins, selected weights restored | `test_validation_uses_only_validation_and_keeps_earliest_tie` |
| Failed microbatch does not commit progress; SIGINT/SIGTERM stop only after accumulated update | Failure test compares weights, sampler, counters, empty optimizer state and deterministic retry; both signals are injected during accumulation and handler restoration is checked |
| Halting targets, expected-step math, stage ceilings and typed resume cursor | Existing hand-calculated objective tests; lower absolute ceiling is a no-op; new bool/fractional-cursor regressions |

**Root-cause correction:** Python's numeric comparisons previously accepted
boolean/fractional progress values. `Trainer.restore` now rejects them before
changing stage, counters or optimizer. No objective, configured budget or
research result was changed. Additional recurrence value remains #82.

### #76 — composite checkpoints/export/provenance: verified for v1

| Requirement group | Implementation and executable evidence |
| --- | --- |
| Exact 4-update versus 2/save/resume/2 CPU continuation | Existing bitwise test compares weights, optimizer, RNG/sampler and deterministic work counters; populated checkpoint fixture adds next-sample equality and committed snapshot/cursor/replay checks |
| Checkpoint versus relocated export execution parity, offline | `test_relocated_bundle_matches_checkpoint_execution_offline` blocks socket connections and asserts identical complete results, successful status, a real read and nonempty consulted record IDs |
| Schema/shapes and semantic identity validation before optimizer work | `artifacts._system`/`resume`; parameterized metadata tests prohibit trainer construction on anchor/cursor/stage/freeze/data/memory mismatch; adapter/tokenizer/nonfinite-weight and payload tamper tests |
| Before/after completion-marker faults | Existing pre-manifest fault plus `test_fault_after_manifest_publication_is_a_complete_boundary`; the former is not loadable, the latter verifies/resumes despite a lost acknowledgement |
| Before/after episode commit faults | Memory transaction tests plus CLI pre-publication rollback and post-publication replay-without-execution tests; prior durable journal and outputs survive failed later publication |
| Private snapshots, declared dependencies, trusted containers and canonical provenance | Private embed rejection/external-reference test, missing-memory CLI rejection, payload-class tampering, and existing checkpoint/provenance/native-export suites |

Parity tests deliberately force EOS/read heads so they cannot pass merely
because both executions exhaust their budgets or consult no records. This is
a mechanics fixture, not a learned-quality assertion. Numerical equivalence is
scoped to the same deterministic CPU environment; CUDA was not rerun locally.
Wall time and peak allocation are measured, not bitwise-resume invariants.

### #78 — CLI/docs/offline acceptance: verified for M1 engineering

| Requirement group | Implementation and executable evidence |
| --- | --- |
| All seven command forms and relevant flags discovered by the existing parser | `tests/test_cognition_cli.py::test_required_cli_surface_is_parser_discovered`; strict config/episode/stage/research preflight tests |
| Existing offline lifecycle, stage transitions, swap/dependency rejection, explicit mutation destination | `tests/test_cognition_acceptance.py` plus CLI regressions for resume conflicts, lower ceilings, missing memory and incompatible modules |
| Successful chronological observation/recall, replay without duplicate writes, immutable exported bundle | `test_cli_episode_commit_recovery_recall_and_immutable_bundle`, `test_lost_episode_commit_ack_replays_without_execution`; artifact identity is unchanged |
| Documentation, costs, troubleshooting, testing and CI | `docs/getting-started-cognition.md`, `docs/implementation/cognition.md`, `docs/testing.md`; existing `.github/workflows/ci.yml` runs unit/acceptance markers, including the offline fixture's 300-second budget |
| Honest research-report boundary | Existing evaluator test requires `partial_single_seed` and null aggregate gates; research output lists missing baseline/aggregate/FLOPs evidence; #77 explicitly retains baseline evaluator/report integration |

**Explicit ownership clarification, not a claim of completed baselines:** #78's
full-study expectation includes causal-LM baselines. Its M1 engineering closure
covers the implemented CLI, modular intervention matrix and honest partial
reporting only. Matched baseline implementation **and CLI/report integration**
remain outstanding in #77; this clarification is recorded in both issues. The
quickstart documents the limitation and rejects research evaluation of an
unfinished/tiny checkpoint. Test data never selects checkpoints.

## Research and review work that remains open

- #77: matched baselines and evaluator/report integration, formal aggregate
  cross-seed/world-grouped uncertainty, and full compute/FLOPs accounting.
- #80–#82: memory access, frontend/generalization diagnostics, adaptive compute.
- Epic #69 and draft PR #79: independent review and a separate main-readiness
  decision. Engineering closure on the shared branch is not a merge to `main`.

Published M1 report bytes, plan hashes, thresholds and trained weights remain
untouched. No new research run or GPU session was started. These audits do not
claim that no other defects exist.

## Executable verification for this audit

### Initial #70–#72 audit (historical local evidence)

Local Python environment: PyTorch `2.15.0+cu132`; these checks ran on CPU.
No new GPU session or training experiment was launched.

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --no-project --python .venv/bin/python python -m pytest -q tests/test_cognition_contracts.py tests/test_cognition_data.py tests/test_cognition_core.py
# 27 passed

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --no-project --python .venv/bin/python python -m pytest -q -rs tests/test_cognition_*.py tests/test_colab_drive_checkpoint.py
# 51 passed, 1 skipped (requires CUDA)
```

The research-run environment previously passed 178 full-suite tests with one
two-GPU skip, plus 32 final model-source cognition tests including CUDA resume.
Those are historical results, not a claim that this audit reran the full suite
or CUDA tests locally. Each published M1 report was also byte-for-byte checked
against the completion ledger SHA-256 and its final checkpoint identity.

### #73–#76/#78 completion audit

Environment: Python 3.12.3, PyTorch 2.15.0, Transformers 5.27.0, CPU FP32.
The first full run exposed a missing optional `datasets` dependency and skipped
optional signing coverage without `cryptography`; both were installed locally
using `uv pip` and the complete suite was rerun. No dependency/lockfile changes
are included in this audit. Installed versions: datasets 5.2.0, cryptography
51.0.1. This is the existing CI selector run locally, not a claim to have rerun
the pinned Python 3.11 GitHub runner.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

uv run --no-project --python .venv/bin/python python -m pytest -q -rs tests/test_cognition_language.py tests/test_cognition_memory.py tests/test_cognition_training.py tests/test_cognition_artifacts.py tests/test_cognition_cli.py tests/test_cognition_acceptance.py
# 74 passed in 42.96s (including the offline lifecycle)

uv run --no-project --python .venv/bin/python python -m pytest -q -rs --require-feature-deps --strict-markers
# 261 passed, 2 skipped in 336.52s

uv run --no-project --python .venv/bin/python python -m pytest -q -rs -m 'unit or acceptance' --require-feature-deps --strict-markers
# 224 passed, 2 skipped, 37 deselected in 322.88s

git diff --check
sha256sum reports/cognition/milestone-1/seed-*-report.json
```

Both skips require unavailable hardware: single-device CUDA cognition resume,
and two-device CUDA training. No GPU tests were represented as locally run.
All three published report SHA-256 values still match their immutable receipts.
The full suite includes existing LM training/recovery, checkpoint, provenance,
federation and native export tests. The offline cognition fixture remained
within its 300-second budget; whole-suite duration is not that fixture's limit.

## Shared feature-branch workflow

- Short-lived branches start from and target `feature/latent-cognitive-core`.
- Review focused child PRs; test them before merging into the integration branch.
- Delete merged child branches; retain the shared branch and draft PR #79.
- Integrate `main` periodically without uncoordinated shared-history rewrites.
- Preserve immutable experiment identities; fixes/new datasets become new studies.
- Decide main readiness separately from engineering issue closure and research
  hypothesis outcomes. The epic #69 remains the cross-milestone tracker.
