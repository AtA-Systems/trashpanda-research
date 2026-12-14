# Checkpoint storage: Drive API and bounded retention

The [interchangeable-bits v2](interchangeable-bits.md) worker uses a synchronous
controller instead of mounting a filesystem on the training machine. This lets the
same worker run without access to the storage account. For this study the controller
uses the Drive API with an app-specific `drive.file` grant. An earlier attempt to
reuse the compute client's OAuth project failed because the API was disabled there;
repeated consent could not resolve that configuration issue.

A disposable write/read/delete check and a separate fresh-process CUDA resume pilot
precede research training. Neither authorization alone nor a successful upload is
proof of recovery. A new client does not imply access to historical checkpoints.

## Retention policy

- Per component: one best-model object and one current verified recovery object.
  If a recovery bundle already embeds the selected best weights, retain **one
  bundle**, not a separate duplicate or full history.
- Publication is transactional: reserve peak space, upload, verify stored content,
  commit/read back the manifest, then delete superseded managed objects.
- Never delete the only good recovery to make an upload fit. Pause instead.
- Scope deletions by study namespace, component and exact object IDs. Never sweep
  an entire Drive, old experiment, broad cache directory or all `*.pt` files.
- Do not collect newer/in-flight generations. Abandoned upload cleanup must first
  establish that its writer is inactive; it is not inferred from age alone.
- Delete transfer staging after successful durable publication. Failed staging is
  bounded and removed after confirmed abandonment; it is not an indefinite backup.
- Keep small result reports, hashes and final metadata, not duplicate model files.
- At study completion, retain the selected model and required final recovery state;
  further archival or deletion of those protected objects is an explicit decision.
- The first tiny study uses a 100 MiB total remote checkpoint cap
  (including in-flight replacement), 10 MiB per component steady-state cap and 100 MiB
  local staging cap. The controller streams these small bundles in memory.
  These are not global limits for larger models.

`src/trashpanda/cognition/checkpoint_retention.py` implements a pure deletion
planner and peak-capacity gate. Tests cover deduplication, protected best weights,
failed publication, hash mismatch, quota exhaustion, history isolation and
in-flight generations. **It does not itself delete files or retrofit the existing
FUSE runner.** The API executor must verify content and committed references before
calling it, execute deletion only in its owned namespace, and report cleanup
failures rather than silently allowing storage growth.

## Recovery checks

Verify the latest committed manifest and its referenced bytes before resuming.
On a lost acknowledgement, retry the same object IDs and content; never assume
that a timeout implies a failed write. If cleanup fails after the commit, retry
cleanup against the verified new head before publishing another generation.
Restore optimizer state, selected weights, validation history needed for selection
and the update cursor. Here each update's batch is derived from its seed and step.
The CUDA pilot checks the resumed optimizer and weights against uninterrupted
training, not just that the stored bytes deserialize.
