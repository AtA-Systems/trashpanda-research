# COG-EXP-012B · Offline evidence

[Protocol](../../../docs/experiments/cognition-slot-fidelity.md) · [Findings](https://github.com/AtA-Systems/trashpanda/wiki/COG-EXP-012B) · [Issue #90](https://github.com/AtA-Systems/trashpanda/issues/90)

`plan.json` pins the diagnostic worlds, source and checkpoint identities before scoring. `complete.json` binds that plan to the environment and four output files. Each seed file records the weight hash, aligned field predictions, wrong donor and seven decoded English outputs for each row. Field values index `FIELDS` in the pinned `src/trashpanda/cognition/tasks.py`. Recreate targets in row order using `scripts.slot_worlds.generate()`; world alone is not unique across templates and fork questions. `summary.json` contains the 90 cells, pooled scores, paired intervals and fork counts. The 576 fork pairs per path are repeats of 96 worlds, not 576 independent graphs.

From a recursive checkout with the upstream test dependencies, replay without checkpoints:

```sh
PYTHONPATH=src:. python -m pytest -q tests/test_slot_*.py
```

No training or model binaries are included. Repeating inference requires private archives matching the three digests. This is a separate CPU diagnostic, not a rerun of Experiment 12.
