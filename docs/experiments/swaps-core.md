# Experiment 3 — replacing a comparison core

**Hypothesis.** A second independently trained core can preserve comparison accuracy between the same frozen encoder and decoder because both boundaries have explicit anchor semantics. The primary estimate is the paired accuracy difference `E0/C1/D0` minus `E0/C0/D0`, on the same cases within each replicate. Report both absolute accuracies too: a small difference alone could mean both fail. No equivalence threshold or test-based selection.

## Frozen protocol

Use `scripts/swaps/core.py`. For each replicate (0, 1, 2; 97 pilot only), compare ordered values 0–7, nearly balanced less/equal/greater. Use the shared bits sampler: two noisy 16-D sensory vectors (book 17), canonical pair (book 31), and a separate 16-D answer vocabulary (first three rows of book 59 in class order). Sensory noise is the sum of four integer uniforms on [-3,3] divided by 64. Anchor jitter is the sum of two on [-2,2] divided by 64, independently per coordinate.

- E: shared slotwise MLP, sensory pair to canonical pair, MSE.
- C: flatten a jittered canonical pair, regress one clean answer vector by MSE. No logits or class loss.
- D: jittered canonical answer vector alone to three logits, cross entropy.

Two independent fits per role, each with two 64-unit tanh hidden layers. No partner data, shared parameters or joint updates. Base seed `300000 + 100 * replicate`; model offsets 0–5 in E0,E1,C0,C1,D0,D1 order, training/validation offsets 10/20 plus model index, test offset 30. Train on 2048 examples, validate on 512. AdamW (lr .003, no decay), batch 128, clip 1; 800 steps for E and D, 1200 for C. Select lowest own validation loss every 100 steps (earliest tie). Freeze all six before evaluation.

## Diagnostics and limits

Score all eight assemblies on 4096 fresh noisy cases. Secondary single swaps change E or D alone from the fixed reference. Also compare C1 vs C0 within each other fixed E/D pairing, not between different partners. For each core with E0/D0, replace only the pair boundary by clean canonical pairs, zeros or a one-row cyclic shift of learned pairs. Separately replace only the answer boundary by canonical answers computed from the true ordered values, zeros or a one-row cyclic shift of learned answers (clean and zero bypass both cores, scored once). Shifts preserve marginals but break alignment. Clean inputs diagnose upstream errors; zero and shifted inputs check dependence. Also score each core on clean pairs by nearest answer anchor, bypassing both learned partners.

All 64 pairs may recur across splits. This tests replacement under supervised finite codebooks, not unseen relations, general reasoning or comparisons across tasks. Assemblies reuse components and cases; neither eight assemblies nor individual examples represent independent training replicates.
