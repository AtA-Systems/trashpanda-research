# Research Milestone 1: engineering audit

[Milestone board](https://github.com/AtA-Systems/trashpanda/milestone/1) ·
[PR #79](https://github.com/AtA-Systems/trashpanda/pull/79) ·
[epic #69](https://github.com/AtA-Systems/trashpanda/issues/69) ·
[initial research evidence](../../reports/cognition/milestone-1/README.md).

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

## Remaining audit queue (not blanket-closed)

| Issue | Disposition and next evidence to check |
| --- | --- |
| #73 language modules | Open for full audit of anchor/calibration identity, independent replacement/freeze evidence, encoder masking/field losses and decoder-only boundary behavior. Research frontend generalization is tracked separately in #81. |
| #74 memory | Open for full audit of record validation, transaction/fault boundaries, replay conflicts, index rebuild and privacy/dependency semantics. Learned read activation belongs to #80, not a storage-quality acceptance target. |
| #75 staged training | Open for full audit of every freeze plan/objective, validation selection/tie behavior, work counters, stopping/signals and canonical LM helper reuse. Completed three-seed execution is evidence, not a substitute for those assertions. |
| #76 artifacts | Open for full audit of negative metadata/identity cases and crash boundaries. In particular, existing tests compare restored weights and run relocated bundles, but do not directly assert checkpoint-vs-bundle episode output/status/read-ID parity on the same episode. Add or locate that explicit evidence before closure. |
| #78 CLI/docs/acceptance | Open for full flag/negative-path/CI audit and documentation reconciliation. The offline lifecycle passes. Resolve the explicit research-baseline CLI expectation against #77 rather than claiming unimplemented baselines are included. |
| #77 broader study | Initial runs and reports are complete/published; matched baselines, formal aggregate uncertainty and full cost/FLOPs accounting remain. Stays open for those deliverables, not because 80% was unmet. |

No claim of complete audit or lack of other defects is made for the remaining
queue. Continue in focused reviews, updating this map and the relevant issues.

## Executable verification for this audit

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

## Shared feature-branch workflow

- Short-lived branches start from and target `feature/latent-cognitive-core`.
- Review focused child PRs; test them before merging into the integration branch.
- Delete merged child branches; retain the shared branch and draft PR #79.
- Integrate `main` periodically without uncoordinated shared-history rewrites.
- Preserve immutable experiment identities; fixes/new datasets become new studies.
- Decide main readiness separately from engineering issue closure and research
  hypothesis outcomes. The epic #69 remains the cross-milestone tracker.
