# Experiment 8 — can different token interfaces use one frozen reasoning core?

**Hypothesis.** If the interfaces preserve node identity on a common categorical
wire, changing the input or output form should cost little exact accuracy relative
to symbol → symbol. Compare each of the nine ordered input/output combinations
with that reference on the same test cases. Report accuracy differences in
percentage points (condition minus reference), overall and by hop count. Inspect
replicate variation; similar scores alone do not establish equivalence.

## Task and fits

Each world is a permutation graph over ten nodes. Starting from the query node,
follow the permutation for 1, 2, 3, 4, 5 or 6 hops. Score the final node, not
intermediate steps. Use three seeds and 4,096 distinct test worlds per seed.
Within a seed, reuse a single learned recurrent core, frozen for all interface
conditions. Do not refit it or train a separate interface for each pairing.

Train each input encoder and output decoder for 400 steps with cross-entropy,
validating every 100 steps. The encoder predicts semantic IDs; the decoder takes
a soft ten-way categorical wire and predicts surface indices. Both are MLPs
with one 64-unit ReLU hidden layer and ten logits, with input widths 32 and 10
respectively. Only data construction and scoring use the fixed dictionaries.
There is no learned answer lookup or graph context in a codec.

## What the modalities mean

`scripts/reasoning/codecs.py` records the forms and class orders in `DESIGN`.
Each semantic ID has one fixed form per mode:

- **symbol:** an opaque eight-hex-digit code, unpacked into 32 bits.
- **text:** a controlled four-letter name, e.g. `luna`, encoded as four ASCII
  bytes, most significant bit first. No vocabulary index is passed to the MLP.
- **image:** a fixed digit stencil, eight rows of four pixels,
  flattened in row order (`#` is ink, `.` is background).

Map bits to −1 and +1. Add independent coordinate noise `(2b − 255) / 1024`
using consecutive bytes `b` from Python `random.Random(seed).randbytes` in
flat token order. This yields exact FP32 values and never flips a bit's sign.
Changing another token does not change the observation at a fixed position.
Reusing a seed replays the noise stream, so use separate observation seeds for
training, validation and test. The runner owns world separation and seed
assignment; the codecs do not enforce split integrity. The ten forms and their
class orders intentionally stay fixed across splits. Held-out worlds and fresh
noise do not test recognition of unseen names, fonts or node identities.

Output is **selection from ten forms**, not free generation. Each mode permutes
its class order. `output_ids` maps semantic targets into that order; `render`
displays the selected index as a code, name or raster. Invert the selected
index with `semantic_ids` before comparing it with the true final node.

A gap can reflect perception or output classification errors, including their
propagation through repeated reasoning. The symbol reference also uses learned
interfaces. This tests isolated token perception and selection around a shared
supervised representation, not natural-language understanding, general vision,
unsupervised alignment or multimodal generation.
