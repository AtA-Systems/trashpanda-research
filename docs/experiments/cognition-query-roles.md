# COG-EXP-013B · Separate queries at fixed capacity

[Issue #92](https://github.com/AtA-Systems/trashpanda/issues/92) · [Journal 012](https://github.com/AtA-Systems/trashpanda/wiki/COG-J-012) · [Discussion #86](https://github.com/AtA-Systems/trashpanda/discussions/86)

## Protocol v1, before fitting

13A did well on assignment lookup but rarely followed both graph requests. Does giving the query its own persistent slots help, without adding parameters or supplying the solution?

**Two layouts.** Use structured inputs only. For n active fact rows preserve their positions 0..n−1. Add n valid `get` rows at positions 16..16+n−1 in both arms. `mixed` keeps the original source/operand/edge and query fields together and leaves the get payloads blank. `separate` moves the last two fields (start or target, requested path label) from each fact to its corresponding get row, replacing them with pad in the fact bank. No new information, duplication of semantic fields, learned adapter or scheduled hop selection. Both banks are visible to the same cross-attention throughout all eight steps. This tests a separate bank inside the existing representation, not a dedicated attention mechanism. The blank markers control the mask, positions and dense tensor sizes, not activation statistics; both layouts differ from M1. Readout compatibility with the frozen projection is part of this treatment.

**Matched capacity.** Start each arm independently from each original M1 checkpoint, not from 13A fits. Reuse 13A's paired training function, original optimizer settings and M1 objective including intermediate supervision. Train the same core and existing state classifier (1,703,426 + 4,626 parameters). Freeze the projection, decoder and all other modules. Record per-child and path counts directly from each checkpoint. Path counts are module totals, not FLOPs or claims that every weight affects a prediction. No width or training-duration intervention. A poor result cannot establish that the core is too small. No retrieval, tools, adaptive exit or text encoding.

**Worlds.** Seed 13002. Exclude M1 and 12–13A world identities; exclude reordered independent assignment sets within this cohort and against 13A. 400 batches of 16: two pairs per group (one, early, late, variables). Randomize symbols, edge/assignment order and question orientation. Test 128 fresh base worlds per group plus 128 each with a shared prefix hop (long_early and long_late). Each test world supplies four tasks:

1. Original question A.
2. Swap query only to B, requiring a different answer.
3. Keep A, alter relevant facts to change its answer by exchanging the two requested outcomes.
4. Keep A, alter irrelevant facts so its answer stays fixed.

One-hop graphs branch from the start. Two-hop graphs branch twice: two first labels, then the same two other labels available at both intermediate nodes. Change only the first (early) or second (late) label. In long graphs the distinguishing label moves one position later. Hold out four-label sets by index sum modulo four (zero only at test). This does not hold out all individual paths. Variables are direct lookup among three distinct assignments. No copy or overwrites. Results are not directly comparable to 13A because topology and training mix differ.

**Outcomes.** Primary comparisons: separate minus mixed in the fraction answering both A and B correctly, separately for early and late. Report the same contrasts for one hop, variables and both length shifts. Average across the three seeds within base world first. Descriptive 95% normal intervals across 128 worlds (sample SD divided by sqrt(128)); no multiplicity correction. An interval above zero favors separation for that group, not necessarily reliable traversal. Also report per-answer accuracy, response changes, both A and relevant correct, both A and irrelevant correct, all four correct and decoder exhaustion (wrong). Record every supervised state head prediction from the mean working state at each iteration. For graphs, score pairs at each actual hop including first divergent hop and terminal hop; report joint correctness of those pairs with the final answers. Variable intermediate targets represent assignments, not query selection, so do not interpret them as branch choices. The state head is a diagnostic readout, not proof the answer causally followed it. The English decoder reads after step eight, not necessarily at the last supervised hop.

**Budget.** Two local CPU workers, one Torch thread each, deterministic FP32, one externally bounded hour, no paid accelerator. Verify all source/data digests, initial weights and parameter counts, seal all six final weights before any scoring. Abort on integrity, nonfinite objective/gradient or timeout. No selection, restart or deployment. Publish predictions, counts and final hashes, not model binaries. From recursive checkout with upstream dependencies:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src:. timeout 3600 \
  python -m scripts.run_roles --output runs/roles-v1 "$A" "$B" "$C"
```
