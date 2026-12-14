# COG-EXP-013A · Can training examples teach the fixed core to follow the query?

[Issue #91](https://github.com/AtA-Systems/trashpanda/issues/91) · [Rationale](https://github.com/AtA-Systems/trashpanda/wiki/COG-J-011) · [Discussion](https://github.com/AtA-Systems/trashpanda/discussions/86)

## Protocol v1, before fitting

12B found that structured inputs often elicited identical answers when the question changed. Is it enough to expose the unchanged architecture to contrasting questions? This study isolates training data, not the complete language POC. The language encoders are bypassed. The English answer decoder remains frozen.

**Three conditions per original checkpoint.** Score all three final M1 systems unchanged. From a separate identical copy for each continuation, fit only `core` and its existing `core_heads` with the pinned M1 `core` objective (including intermediate state supervision), eight fixed steps, no memory reads or tools. Reset AdamW with checkpoint configuration LR, weight decay and gradient clip. No trace is provided at inference. Compare:

* `repeat`: draw one question per world and present that question twice.
* `paired`: present that same first question and the contrasting second one, with exactly the same facts and fact order.

Both arms train for 400 updates of 16 presentations: four graph pairs and four variable pairs per update, same worlds and order across arms and seeds. No new loss, contrastive term, architecture change, curriculum, validation selection or early stopping. The duplicate control matches worlds, updates and presentations, not unique supervised examples or effective gradient diversity. A difference tests the benefit of adding contrasting questions instead of repetitions, not simultaneous pairing versus shuffled pairs. Improvement over frozen alone could reflect ordinary exposure to new tasks. Neither continuation reproduces the entire original M1 training distribution.

**Worlds.** Seed 13001. Exclude M1, 12 and 12B, and prevent train/test overlap ignoring queries and graph edge order. Two-step graphs branch on the first requested label; the last label is identical on both outgoing paths. Only the first requested label changes. Random edge order and repeated final labels defeat single-sink and last-label shortcuts, not every possible shortcut. Variables assign distinct values to three different entities and query two of them; change only the requested entity. Randomize symbols and which question comes first. Test 256 fresh pairs per group: graph, variables, graph with an extra shared prefix hop, variables with a fourth assignment (second distractor). Shifts are reported separately, not pooled. Within 13A, even permutations of identical assignment sets are excluded. The extra assignment is semantically irrelevant to both queries. No reassignment or copy inference is tested here.

**Scoring.** Seal all six final models before any test scoring. Decode structured inputs via eight fixed steps. Primary outcome is both answers exactly correct on the same world. Primary contrasts are paired minus repeat separately on graph and variables. Also report paired and repeat versus frozen, per-seed both-correct, ordinary per-answer exact accuracy, answer-change fraction and decoder exhaustion (wrong). A changed wrong answer does not count as success. Endpoints are the canonical entity/value tokens. Average each paired difference over checkpoints within a world, then average across worlds with descriptive 95% normal intervals (sample SD / sqrt(256), no multiplicity correction, conditional on these original checkpoints and this training stream). Intervals entirely above zero support a positive effect for that task. Similar gains in both trained arms favor exposure over any demonstrated added benefit of contrast. Low scores in both do not establish an architectural impossibility. No claim of general reasoning, old-task retention or language transfer.

**Execution.** CPU FP32, two independent workers, one Torch thread each, 60-minute external deadline. Three private archives verified by digest, bundle ID and frozen weight hashes. No Colab. Abort on integrity failure, nonfinite loss/gradient or timeout. Single run, no sweep or restart. Final continuations are experimental, not selected deployment artifacts; keep hashes and training summaries, not model binaries. Public prediction replay does not require weights. From recursive checkout with upstream dependencies:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src:. timeout 3600 \
  python -m scripts.run_query --output runs/query-v1 "$A" "$B" "$C"
```
