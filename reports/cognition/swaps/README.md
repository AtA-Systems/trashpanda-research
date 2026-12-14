# Independent component replacement: experiments 2–5

The question was whether separately trained components can be exchanged without
retraining the rest of the system. **Yes on these tasks, when both sides share a
representation.** Compatibility does not ensure identical predictions, and a model
that improves one assembly may harm another. There is no single pooled score.

| Separate study | Main observation | Bound on interpretation |
|---|---|---|
| [2. Architecture](architecture/RESULTS.md) | All nine pairings scored 96.17–100%. Transformer encoders gave no observed errors with any decoder. | Eight familiar values, not general architecture independence. |
| [3. Core](core/RESULTS.md) | Swapping just the core changed 99.21% to 99.06%. The direction depended on partners and seed. | A supervised comparison core, not general reasoning. |
| [4. Composition](composition/RESULTS.md) | All four pairings scored 97.59–98.91% on held-out entities, 1.04–2.33 points below familiar entities. | Supplied slots, familiar attributes, one partition. |
| [5. Learned interface](learned/RESULTS.md) | Shared learned dictionaries gave 99.37–99.87%. Two forced A1/B crossings scored 46.72% and 50.90%; explicit alignment restored 99.66% and 99.60%. | Alignment used the whole eight-value vocabulary. |

All four plans were frozen before research training. Each study has its own test
cases, fixed reference, three training replicates, negative controls, strict CUDA
restart pilot and completion digest. The 12 replicates total 73,200 optimizer
updates across 78 fits, excluding pilots. Each report includes every condition,
per-seed scores, conditional paired intervals, raw predictions and training metadata.
See [execution and reproduction](../../../docs/experiments/swaps.md) for the methods.

## Follow-up: experiment 6

[Partial-vocabulary translation](transfer/RESULTS.md) tests whether a map can
recover meanings it never saw paired. This separate 64-meaning task scored
51.25% with 16 paired meanings and 92.44% with 32, versus 1.01% without a map.
Both endpoints already knew every meaning individually.
