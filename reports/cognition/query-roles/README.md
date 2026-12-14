# COG-EXP-013B · Query roles at fixed capacity

[Protocol](../../../docs/experiments/cognition-query-roles.md) · [Issue #92](https://github.com/AtA-Systems/trashpanda/issues/92) · [Findings](https://github.com/AtA-Systems/trashpanda/wiki/COG-EXP-013B)

`plan.json` binds sources, datasets and M1 identities before training. `complete.json` binds the execution environment, revision and four outputs. `parameters.json` records three model inventories. `english` counts the core, English encoder and decoder only. Add `projection` for the historical memory-capable path; add both Spanish components as well for the historical bilingual union. `structured` counts the core, input projection and English decoder; `trainable` covers the core and auxiliary state head. `total` includes dormant replacements and heads. These are module totals, not FLOPs. `training.json` records the final seals, mean objective over first/last 20 updates and per-fit wall seconds (overlapping workers).

`predictions.json` is indexed by original seed, layout, ordered test world from `scripts.role_data.generate()['test']`, then intervention (A, B, relevant, irrelevant). States are the eight classifier predictions, not ground truth or latent tensors. `null` denotes decoder exhaustion. `summary.json` reports fractions, not percentages. Replay with upstream test dependencies in a recursive checkout:

```sh
PYTHONPATH=src:. python -m pytest -q tests/test_role_*.py
```

Replay does not require checkpoints. Regenerating the training run requires the private M1 archives matching the plan. No model binaries are included.
