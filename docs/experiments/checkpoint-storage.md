# Checkpoint storage: Drive API and bounded retention

Status: storage migration preparation; **not connected to a working Drive API
application and not yet wired into the research runner**. No new GPU allocation
is authorized by this document. The original four-hour ceiling is not reset.

## Authorization finding (2026-12-13)

The official google-colab-cli 0.8.1 public OAuth scope list includes `drive.file`.
Its existing login can be used through the SDK's authorized session without
printing/copying credentials. The agent process must use the same user-session
keyring bus as the CLI wrapper. A noninteractive Drive v3 probe using that session
returned HTTP 403 / `PERMISSION_DENIED`, reason `accessNotConfigured` /
`SERVICE_DISABLED`. This is an API-project configuration problem, not something
another browser consent prompt alone will repair.

The supported migration requires a Drive-enabled OAuth application and a callback
usable from the user's browser. The user cannot access agent terminals. Do not
suggest localhost callbacks unless reachable from that browser, ask for secrets in
chat, reuse undocumented OAuth client configuration, or automatically repeat
consent. A refresh credential should remain in the controller's keyring; do not
place a reusable account credential on an ephemeral GPU VM. Runtime access and
refresh/expiry handling must be designed and tested before training resumes.

Use the narrow `drive.file` scope for newly created study artifacts. This does not
authorize assuming access to historical files created through another client.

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
- The first tiny study will have a proposed 100 MiB total remote checkpoint cap
  (including in-flight replacement), 10 MiB per component steady-state cap and 100 MiB
  local staging cap. Confirm actual serialized sizes before freezing this policy.
  These are not global limits for larger models.

`src/trashpanda/cognition/checkpoint_retention.py` implements a pure deletion
planner and peak-capacity gate. Tests cover deduplication, protected best weights,
failed publication, hash mismatch, quota exhaustion, history isolation and
in-flight generations. **It does not itself delete files or retrofit the existing
FUSE runner.** The API executor must verify content and committed references before
calling it, execute deletion only in its owned namespace, and report cleanup
failures rather than silently allowing storage growth.

## Remaining gates

1. Configure the Drive-enabled OAuth project and browser-only callback; verify
   noninteractive refresh without exposing credentials.
2. Upload/read/hash/delete a small disposable object. Verify it is actually gone;
   merely moving a file to Drive trash does not reclaim quota immediately.
3. Integrate direct API transfer, expiry handling and bounded cleanup with the
   checkpoint driver. Test failures before/after manifest publication, deletion
   failures, quota checks, and interrupted upload recovery.
4. Publish a new source/plan revision. Preserve the previous unexecuted plan rather
   than claiming its storage implementation or CUDA pilot was exercised.
5. Only then consider a GPU pilot within the remaining authorized budget. No
   research training or new storage validation has run on a GPU.
