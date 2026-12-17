# 14F v2 · Portable runner and evidence contract

**Implementation preflight, not an execution freeze.** [Design and scientific gates](cognition-e14f.md) · [Reservation audit](../../reports/cognition/e14f/README.md). No manifest has been approved. The trusted dispatch pin in [the worker boundary](../../scripts/e14f_runner.py) is unset. The library does not provision compute, authorize a launch, or change a milestone. No prior authorization or score claim is valid here.

## Reproduce the CPU preflight

From a clean recursive research checkout with software `f90a4261c8c8f9723967ab5fec7432af5340a151` and the CPU dependencies (CPython 3.13.18, torch 2.16.0+cpu, transformers 5.24.1, numpy 2.5.5, safetensors 0.8.0, pytest 9.2.0):

```sh
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
python -m pytest -q tests/test_e14f*.py tests/test_e14e*.py tests/test_e14_d_decision.py tests/test_e14_swap.py
```

No private files, membership export, historical panel, compute service or real experiment needed. The CPU tests exercise two different things:

- A small synthetic network uses actual prefix → S transfer, all four fitted replacements, local evaluation, immutable checkpoint reload and both scoring scopes. Sparse versus dense checks and interrupted versus uninterrupted updates are compared separately on reduced clocks, including batches, optimizer, modes, RNG and weights. This checks implementation equivalence on fixtures, **not** T4 parity or quality.
- A separate synthetic ledger uses all 30 v2 job identities, 110 publications, 245 validation points, ten certificates and ten ordered claims with full-size masks. It tests evidence joins, missing data, thresholds, rejection and precedence without a model result. A fabricated PASS here is a unit-test expectation only.

## Trust boundary and freeze inputs

`e14f_evidence.manifest` fixes schema `14F-v2/evidence-1`, the design digest, software, environment, report, inventory and ordered panel commitments, validation slice, ten score targets, proposed five-hour clock and separate inventory/authorization digests. The authorization must refer to the approved *inputs*, not its own digest. The externally trusted manifest pin is `e14_lock.digest(manifest)`. `e14f_runner.source_sha()` hashes the relative paths and contents of the Python sources under `scripts/` and `src/trashpanda/` and the two 14F protocol documents; package exactly these sources from the reviewed clean revision. Include the pinned public metadata consumed by the design, support, and reservation checks. Validate the software revision, environment and package before importing the worker. A release launcher must set the trusted pin independently of requests. A source hash does not authenticate its author.

**Before any allocation:** obtain prospective scope/closure and inventory sign-off, review the implementation and resource proposal, complete the separate durable controller and release-monitor preflight, and obtain new compute authorization. The external controller must verify storage and headroom, establish the non-resettable start time before provisioning, bind the approved manifest to that clock and keep a single authoritative append-only journal. Neither the portable library nor a locally supplied manifest proves external authorization, exclusive ownership, storage durability, elapsed GPU use or release. Keep a separate operational audit of those facts, including recovery events. No scientific verdict overrides a failed operational audit.

## One fit operation per worker process

1. `e14f_runner.fit` receives the authorized manifest, complete verified publication prefix, restore-drill receipt (initially null), **non-test** bundle, checkpoint directory and two controller callbacks. Do not mount a panel, old archive, membership ledger or evaluation directory in this worker. The ordered journal alone determines the next job, dependency, and latest legal resume point. Terminal jobs cannot resume. Do not truncate a journal to retry work.
2. `e14f_fit` derives optimizer, routing and cadence from v2. An immutable file is addressed by its own SHA-256; restore checks the identity, sampler replay, moment inventory and clocks, history, RNG and fingerprint. For `publish(path, receipt)`, the trusted controller must hash, persist, independently read back and verify the bytes, stamp `verified_at` and append the receipt **before** acknowledging. A callback failure interrupts the worker; reconcile pending bytes before any resume. Files can be evicted locally only after durable acknowledgment. Preserve the verified parent and latest active state.
3. The first process returns `cold-restore-required` immediately after the first publication. Start a new process with the independently restored step-250 file. `restored(receipt)` must durably record the cold read before continuing. The regular resume path independently validates the live stream and RNG. The external journal must demonstrate the process boundary and verified source of restored bytes.
4. `e14f_identity` checks the committed slice (`e14_lock.digest` of the first 32 validation A/B pairs per task: `0f6f70c053f29ac816ab49fdb0c990391968e2b3e7e217378e237b4ec8d05cef`). Each terminal encoder certificate includes full 14E local measurements. Per bank there are 2, 6, 6, 3 active rows respectively, each valid 64 times. All other slots are absent. The verifier reconstructs the three thresholds, including a **strict** loss and slot boundary. A finite rejection is recorded and still scored.
5. `seal(manifest, publications, drill, sealed_at)` verifies the ordered fit ledger and all certificate bindings. Keep `{manifest, publications, drill, seal}` as `fitted`. Seal strictly before deadline minus 1,800 seconds. No score-time inputs before this barrier. Use `training.weight_hash` for modules, never the old refit serializer or a whole checkpoint file digest.

## Scoring and offline verification

- Only the post-seal custodian `e14f_panel.materialize` may reconstruct the reserved question bytes using the existing approved opaque inventory. It verifies the inventory, proposal counts and ordered per-task commitments. It does not need any old test panel. Ship only the committed question bytes to the isolated scoring worker. No export helper belongs in a run workflow.
- Call `begin_claim(fitted, records, persistent_claim_directory)` at the controller. Commit each exclusive lock before dispatch. `score` checks the expected claim chain and writes its own exclusive lock before loading files or reading question bytes. Use one stable controller directory across recoveries. An unfinished claim is **not retryable**. Stop incomplete. Keep all five main claims before any replacement claims. Enforce the 180-second shutdown margin outside the worker as well as inside it.
- The score loader verifies actual checkpoint bytes and reconstructs module maps before opening the panel. `e14f_score` uses read-only route views, runtime forward hooks and answer-object checks. Hooks and modes roll back on exceptions; changed weights or aliases invalidate a result. It records calibration and per-question semantic, form and exhausted masks with bit `i` denoting accepted world `i`. Only quartets have all-four masks. Main has four paths; replacement has eight swaps and nine controls. No main-path regeneration.
- Archive the exact bundle `{fitted, scores}`. `scores` is an ordered list of `{claim, output, output_sha}`. Each claim binds the preceding record digest (first: fit seal digest). Independently retain the manifest pin and `e14_lock.digest(bundle)` in the trusted external journal. Neither pin should be obtained by hashing a suspect bundle at verification time. Verify with the frozen source, no panel or model payload:

```sh
python -m scripts.e14f_evidence evidence.json --manifest-sha "$TRUSTED_MANIFEST_SHA" \
  --evidence-sha "$TRUSTED_EVIDENCE_SHA" > decision.json
```

Malformed or incomplete scientific evidence returns `invalid/incomplete` and exit 2. Do not treat a crashed verifier as an experimental result. `e14f_decision` independently validates route maps, mask arithmetic, denominators and calibration, then reports all violations and the design verdict. Primary gates include **all attempts**. Certified-only summaries, individual integration diagnostics (the per-parent 12-break limit), variation and leave-one-parent-out counts are descriptive. An offline replay checks recorded measurements and joins; it cannot re-observe a forward pass or prove that no external action went unrecorded.
