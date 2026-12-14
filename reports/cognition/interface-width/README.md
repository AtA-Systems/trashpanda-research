# COG-EXP-013C2 · Native input and output widths

[Protocol](../../../docs/experiments/cognition-interface-width.md) · [Issue #94](https://github.com/AtA-Systems/trashpanda/issues/94) · [Findings](https://github.com/AtA-Systems/trashpanda/wiki/COG-EXP-013C2)

`plan.json` pins the three datasets and evaluation sources. `complete.json` records the frozen source revision, environment, elapsed seconds, Linux peak process RSS and output hashes. `calibration.json` is keyed by seed-width; `training.json` by seed-input-output. Curves are means of consecutive 50-update blocks. Fit times overlap; FLOPs count supported forward/backward operations per batch, not optimizer, endpoint or system costs. Core counts include unused memory modules. The same internal core architecture is used in all cells; adapters vary.

`predictions.json` is indexed by seed, input-output width, test pair in `scripts.wire_data.generate()['test']` order and question. State, slot and answer arrays are in step order 1–8. An exhausted decode is null. `summary.json` reports fractions and world-level contrasts, not percentages. See the protocol for interpretation. The study trains all components from scratch, with no private model inputs.

Replay the predictions and recompute the paired effects in a recursive checkout with the upstream test dependencies:

```sh
PYTHONPATH=src:. python -m pytest -q tests/test_wire_*.py
```
