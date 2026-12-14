# COG-EXP-013A · Query training evidence

[Protocol](../../../docs/experiments/cognition-query-training.md) · [Issue #91](https://github.com/AtA-Systems/trashpanda/issues/91) · [Findings](https://github.com/AtA-Systems/trashpanda/wiki/COG-EXP-013A)

`plan.json` binds the pre-fit sources, training/test hashes and three checkpoint identities. `training.json` records six final seals, parameter counts, mean objective over the first and last 20 updates and wall seconds per fit (workers overlap). `predictions.json` is indexed by M1 seed, then condition, then the ordered test pair from `scripts.query_data.generate()['test']`, then question. `null` means decoder exhaustion. `summary.json` reports fractions, not percentages. `complete.json` records the environment, source revision and output hashes.

With the recursive checkout and upstream test dependencies:

```sh
PYTHONPATH=src:. python -m pytest -q tests/test_query_*.py
```

Replay regenerates the tasks and recomputes statistics without private checkpoints. Actual fitting needs the original archives. No model binaries are provided. The two continuations are research controls, not updated software defaults.
