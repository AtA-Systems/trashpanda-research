# Experiment 5 — learned interfaces

**Question.** Can learned features replace the hand-designed wire without joint
partner training? This is a supervised reference model experiment, not a test of
spontaneous agreement. The task is the same three-way comparison of two noisy
values 0–7 as experiment 1. The wire is two ordered 16-dimensional FP32 slots.

Train two independently initialized classifiers A and B on separate noisy samples
to identify individual values (not compare pairs). Each has a 64-unit hidden layer
and a 16-unit penultimate layer, both Tanh. Select by validation cross-entropy and
freeze. For each clean sensory prototype, normalize its penultimate features to
unit length. This supplies eight learned vectors per classifier. Their geometry is
not optimized for partner compatibility. No end-to-end gradients reach a teacher.

Independently train width-64 Tanh encoders on noisy observations to regress these
vectors (MSE) and decoders on jittered vectors to predict comparison labels
(cross-entropy). Fixed, A1 and B share endpoint seeds and batches so the dictionary
is the intervention. A2 has a second independent endpoint seed using dictionary A.
Both teachers and every partner use separate training and validation examples.

Primary: compare the four A pairings and B/B against fixed/fixed. Secondary:
all mismatches in the 4×4 grid, shuffled/zero A messages and ideal teacher wires.
For A1→B and B→A1, additionally fit a minimum-norm linear map using the eight
corresponding prototype vectors only. This **uses known correspondence for the
entire vocabulary**. Compare with raw mismatches; it is not unsupervised alignment.
Cross-dictionary scores are forced diagnostics, not compatible swaps. Accuracy
measures held-out noise, not unseen values. Differences may reflect dictionary
geometry or normalization as well as alignment. See [shared execution](swaps.md).
