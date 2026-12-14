# COG-EXP-012 · Evaluation evidence

[Wiki findings](https://github.com/AtA-Systems/trashpanda/wiki/COG-EXP-012) · [Issue #81](https://github.com/AtA-Systems/trashpanda/issues/81) · [Frozen source](https://github.com/AtA-Systems/trashpanda-research/tree/3e212f49d6a514da051e37ce8cadb2394bd58331)

The [execution record](../../../docs/experiments/cognition-interface-execution.md)
adopted the original [candidate methods](../../../docs/experiments/cognition-interface-fidelity.md).
Their historical status labels are preserved for digest verification. The [execution
manifest](plan.json) binds the [candidate](candidate.json), which identifies all
three M1 checkpoints, the template pairs and split digests. [Resource accounting](execution.json)
is separate from the [worker's completion receipt](complete.json).

| Split | Per-seed predictions | Paired estimates and cell statistics |
|---|---|---|
| Validation | [0](validation-0.json), [1](validation-1.json), [2](validation-2.json) | [Summary](validation-summary.json) |
| Test | [0](test-0.json), [1](test-1.json), [2](test-2.json) | [Summary](test-summary.json) |

In a [recursive checkout](../../../README.md) with dependencies installed:

```sh
python -m pytest -q tests/test_interface_publication.py tests/test_run_fidelity.py tests/test_fidelity_*.py
```

No GPU or private checkpoints are needed for this replay. It rebuilds the
fixtures, checks digests, world/template pairing, cyclic donors and weight
identities, and recomputes both summaries. This verifies recorded predictions,
not a new model inference run. `tasks.*.primary` is English input minus structured
input with English output. `interaction` is the change in that difference from
familiar to held-out wording. Rates are fractions. Aggregate cells by `n`, not
by counting cells; graph cells have twice the support of each variable operation.
A null decoded answer means exhaustion. `mask_error` is per slot, not per world.
