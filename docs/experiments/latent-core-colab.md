# Colab execution amendment (before research training)

This is an execution-only amendment to `latent-core-protocol.md`, not a change
to its hypotheses, gates, split identities, selection rules or update budgets.
The original CPU plan remains at `reports/cognition/research-plan.json`.
Resolved GPU configurations and hardware are frozen in
`reports/cognition/colab-plan.json`. No pilot weights are used for research.

## Execution

- Seeds **0, 1, 2**, each starting independently from scratch; FP32 on one Tesla
  T4 (15,637,086,208 bytes), one CPU thread. The same slot dimensions, batch 32,
  microbatch 8, 2,000 updates per stage/module, validation/checkpoint every 100,
  and validation-only stage selection are retained. Total cap: 66,000 updates.
- CUDA is explicit, not an implicit fallback. CPU remains supported unchanged.
  Memory/index storage and ranking remain on CPU; only float slot/query tensors
  cross the device boundary. Tokenization remains in the language modules.
- `CUBLAS_WORKSPACE_CONFIG=:4096:8` and strict deterministic CUDA algorithms;
  unsupported nondeterministic operations fail rather than silently continuing.
  CUDA resume comparisons use `rtol=1e-5, atol=1e-6` on the same software/GPU;
  they are not a cross-hardware bitwise guarantee.
- The 22-update train/validation-only pilot estimated **18,299 seconds** for all
  three seeds, excluding checkpoint transfers, process startup and final research
  evaluation. Actual totals are recorded independently. No test outcome was used
  to select budgets. At launch, T4 usage is **1.32 compute units/hour**.
- One session, `tp77-seeds`; **12-hour session budget** (at most about 15.84
  units at the observed rate, excluding setup). No automatic GPU tier upgrade.
  Work rotates across seeds in 100-update chunks. Each chunk calls the existing
  canonical `Trainer.run`; this script does not implement another optimizer.

## Persistence and recovery

Drive authorization is separate from Colab login and was unavailable. Instead,
`scripts/cognition_colab.py` downloads each complete immutable boundary and its
original dataset to `runs/colab-seeds/live/` on the initiating machine. It checks
the transfer SHA-256 and canonical provenance before acknowledging the boundary.
No further updates for that seed are authorized until this succeeds. Only then
is the previous copy deleted; disk use is bounded by the latest three boundaries
and one in-flight transfer. A segment ledger retains artifact IDs, counters,
stage/update positions, and observed wall times.

A tiny CUDA 2-update checkpoint must be downloaded, verified off-VM, uploaded
again and resumed in a fresh process before research training. Its continuation
must agree with uninterrupted execution for weights, optimizer, sampler and RNG.
The hardware-gated integration test also covers all 11 stages and portable export.

Example supervisor (run only on the already provisioned, verified session):

```sh
PYTHONPATH=src python3 scripts/cognition_colab.py supervise \
  --session tp77-seeds --identity ~/.ssh/trashpanda_colab_ed25519 \
  --plan reports/cognition/colab-plan.json \
  --output runs/colab-seeds/live --max-hours 12
```

The runtime must contain the pinned source in `/content/trashpanda`, its uv
system-site-packages environment at `/content/tp-venv`, and the frozen plan at
`/content/tp77-plan.json`. Do not replace its CUDA torch wheel. Source snapshots,
pilot details and logs are retained locally beside `live/`.

On VM loss, do not blindly rerun: restore each local checkpoint and data under
its original `/content/tp77/seed-N/` path, restore its receipt, and verify hashes
before resuming. If a boundary was produced but transfer failed, the worker
returns that same receipt rather than repeating training. An interrupted script
retains the remote session for recovery; the separate session-budget watchdog
releases it at the hard deadline. No uncommitted optimizer work is recoverable.

## Evidence boundary

After all stages, the supervisor runs the preregistered research evaluation for
each seed, copies and verifies the reports, then releases the session. Reports
include world-grouped observations for later aggregate uncertainty calculation.
The latest checkpoints and raw reports remain local; they are not Git payloads.

These three modular runs **do not complete #77 by themselves**. Matched causal-LM
baselines, aggregate uncertainty and full FLOPs accounting still need separate
execution/reporting. Training/validation, checkpoint overhead, evaluation and
setup costs must not be conflated. No gate is passed merely by starting a run.
