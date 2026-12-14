# Experiment 6 — can a translator recover meanings it never saw paired?

Experiment 5 supplied all eight meanings to a linear translator operating in 16
dimensions. It demonstrated calibration, not generalization. Here the translator
has fewer correspondences than meanings, and must predict the exact meaning,
not a three-way relation. Absolute accuracies are not comparable across studies.

**Primary contrast, fixed before training:** mean exact accuracy with 16 paired
prototypes minus unaligned accuracy on 32 entirely separate meanings. Weight
both directions and three training replicates equally. A gain measures transfer,
not equivalence to a native model. Compare against deliberately incorrect pairs
and the full-dictionary diagnostic before interpreting it.

## Task and separation

A meaning is an ordered pair of attributes, each in 0–7, giving 64 IDs. The two
domains have different sensory codebooks, initialization, observation noise and
minibatch streams. Each network sees all 64 IDs separately, never its partner's
outputs during training. Each maps 32 input coordinates through 64 and then 16
Tanh units. A linear head predicts both attributes with two eight-way losses.
The translation boundary is the **16-dimensional hidden state**, before the head.
The two networks share supervision and architecture, not a hidden codebook.

Per seed, permute the eight values of each attribute independently. Eight cyclic
matchings between these lists partition the vocabulary. The first four supply
nested alignment sets of 8, 16, 24 and 32. Every prefix covers every value of
both factors equally. The remaining four matchings are the common test set for
all conditions. No fitted partial map sees these 32 correspondences. Test each
meaning on 128 fresh noisy views per direction. Test IDs are used only for
scoring. This is not zero-shot concept learning: it tests new **correspondences**
between known structured concepts. Small sets can confound the two factors;
for example, eight pairs show only one partner for each individual value.

## Fits and controls

Freeze each endpoint at its own earliest best validation loss. From clean paired
prototypes extract hidden rows X and Y. Fit W = (XᵀX + 0.1 I)⁻¹ XᵀY in double
precision without an intercept, then send noisy source states through W to the
frozen target head. No target-head retraining or hyperparameter selection.

- **Self:** native source head. **Raw:** other head with no map.
- **Shuffled:** 16 pairs with a fixed derangement of the target rows.
- **OLS16:** unregularized minimum-norm map at 16 pairs, as in experiment 5.
- **Full:** ridge using all 64 correspondences, intentionally including test
  meanings, never their noisy examples. This is not evidence of transfer.

Report all conditions and both directions. The 95% paired bootstrap resamples
32 whole meanings per training seed, keeping their 128 views and both directions
together (4,000 draws, RNG seed 0). Intervals describe differences vs raw,
conditional on these fits and partitions, not variability over new training runs.
Seed-specific scores and per-meaning accuracies expose concentration of gains.

## Reproduce

See [frozen inputs and configuration](../../reports/cognition/swaps/transfer/plan.json).
Three training seeds (0–2); separate seed 97 fresh-process CUDA pilot compares
4 updates with 2/save/reload/2, including optimizer and selected weights. Both
models train for 1,200 updates each; all three replicate bundles are sealed before
scoring. One absolute four-hour T4 deadline covers all phases and retries. Use a
durable directory on the same machine or the [controller protocol](swaps.md).

```sh
set -e
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
plan=reports/cognition/swaps/transfer/plan.json
sha=$(sha256sum "$plan" | cut -d' ' -f1)
out=runs/replication/transfer
for phase in initial resume research; do
  python -m scripts.swaps.transfer_run "$phase" transfer --plan "$plan" --sha256 "$sha" \
    --directory "$out" --deadline "${DEADLINE:?set authorized Unix deadline}"
done
python -m scripts.swaps.transfer_stats --raw "$out/results.json" --output "$out/summary.json"
```
