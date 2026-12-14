# Four independent replacement studies

Each question has a separate plan, pilot, training run, storage namespace, test set
and report. The shared runner fixes the mechanics, not the scientific treatment.
No study consumes another study's weights, pilot, predictions or validation scores.

| Study | Intervention | Primary comparison |
|---|---|---|
| [2 · architecture](swaps-architecture.md) | Change the model family on either side | Four single swaps vs MLP/MLP |
| [3 · core](swaps-core.md) | Replace the independently trained middle module | C1 vs C0, with E0 and D0 unchanged |
| [4 · composition](swaps-composition.md) | Withhold entire height–mass combinations from all roles | Joint relation accuracy on unseen vs seen entities for each assembly |
| [5 · learned](swaps-learned.md) | Replace the fixed dictionary with a learned one | Independently trained partners sharing learned features vs fixed features |

## Prespecified execution

Each plan records source, data and configuration identities for three independent
training replicates (0, 1, 2) and a disjoint mechanics pilot (97). The sampler
uses fresh noise in each split. For learned interfaces the frozen hashes cover
the input observations, values and jitter before applying each frozen teacher;
the selected teacher weight hashes are recorded in the results. All studies use
AdamW, learning rate 0.003, no weight decay, batch 128 with replacement and global
gradient norm clipping at 1. Each model selects its earliest minimum on its own
validation loss every 100 updates. The optimizer update counts are fixed per role.
There is no joint selection, test-guided calibration or binary equivalence threshold.

Pilot every model type on a T4 with strict deterministic algorithms. Compare four
updates with two followed by durable publication, reload in a separate process and
two more. Compare model, selected weights, optimizer moments, validation history
and cursor (rtol 1e-5, atol 1e-6). Batch sampling is a function of seed and step;
there is no dropout. A pilot failure blocks that experiment. Checkpoint research
at replicate boundaries: one immutable bundle of final optimizer states and selected
models per seed. If interrupted mid-replicate, repeat only the uncommitted work.
All three replicates are sealed before computing the study's test predictions.

Each seed supplies 4,096 cases shared by all pairings in that study. Report the
mean of three accuracies and all individual seed values, including controls and
failures. Study 4 uses two separate strata of 2,048 cases per seed. Deltas are
in percentage points relative to the prespecified reference in that stratum.
Harm/gain counts are paired losses/wins of correctness vs the reference. Intervals
are pointwise 95% paired percentile bootstraps (4,000 draws, seed 0): resample
the histogram of correctness differences within seed and stratum, then average
seeds equally. These describe case variation conditional on the fitted models,
not generalization across training runs or new semantic vocabularies. In study 4
the same scenes recur with fresh noise: the interval is not a scene-clustered
estimate. Do not pool pairings, compare accuracy across tasks as a ranking, or
interpret a small observed difference as proof of equivalence.

## Reproduction

Use the repository's Python environment with NumPy, PyTorch 2.14.1+cu130 and a
Tesla T4. The four studies shared one 16-hour wall-clock ceiling including setup,
failures and pilot time. A scheduler must enforce a single deadline and release
the runtime on exit. Supply that absolute Unix timestamp as `DEADLINE` and use a
durable, empty output directory per study. Example for study 2:

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
study=architecture  # alternatively: core, composition, learned
plan=reports/cognition/swaps/$study/plan.json
sha=$(sha256sum "$plan" | cut -d' ' -f1)
out=runs/replication/$study
for phase in initial resume research; do
  python -m scripts.swaps.run "$phase" "$study" --plan "$plan" --sha256 "$sha" \
    --directory "$out" --deadline "${DEADLINE:?set an authorized deadline}" || exit 1
done
python -m scripts.swaps.summary --raw "$out/results.json" --output "$out/summary.json"
```

The filesystem backend needs a durable volume and a single writer. Without
`--directory` use the [controller protocol](interchangeable-bits.md) with a fresh
namespace per plan. Each key (`boundary`, `pilot`, `seed-0`…`seed-2`, `results`,
`complete`) has one immutable generation. The completion marker binds the exact
results bytes to the canonical plan identity. File SHA-256 and canonical JSON
identity are distinct. The runner verifies the source and data digests; never
edit a frozen plan in place. For a new study revision use `python -m scripts.swaps.run
freeze STUDY --plan NEW_PATH` before any research training.

[Completed reports and primary results](https://github.com/AtA-Systems/trashpanda/wiki/Cognition-Component-Studies)
