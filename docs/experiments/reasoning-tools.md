# Experiment 10 — adaptive local tool calls

**Question.** Can one supervised policy route four programs through the same two tools, carrying a live result into the next call? The primary prediction is `learned_tools`. Expect an advantage over `direct_no_tools` on the three lookup groups, not necessarily on pure arithmetic. Expect either return intervention to reduce accuracy. Inspect each group and both exact-call diagnostics before attributing final accuracy to correct execution. These are hypotheses, not results.

## Worlds and programs

Each instruction has four local tokens: a program name and digits `a,b,c`. Semantic IDs are 10–13 for the programs in the order below and 0–9 for digits. Each surface token independently uses either its semantic ID or that ID plus 14. Digits are independent uniform draws, including unused distractors. `A(x,y) = (x+y) mod 10`; `L(x)` indexes the current example's private permutation of 0–9. The same permutation answers both calls within a case, never across cases in a split or replicate's other splits. There is no external service, retrieval corpus or persistent tool state.

| Group | First call → r | Second call → answer |
|---|---|---|
| add_lookup | A(a,b) | L(r) |
| lookup_add | L(b) | A(r,c) |
| lookup_lookup | L(c) | L(r) |
| add_add | A(b,c) | A(r,a) |

Per seed, Python `random.Random` samples 22,528 ranks without replacement from 10! possibilities. Mixed-radix unranking assigns distinct permutations to train (16,384), validation (2,048) and test (4,096), in that order. Separate split RNGs shuffle exactly equal program counts and generate tokens. Test has 1,024 cases per group. Tables may recur **between** independent seeds; instruction strings and arithmetic outcomes can recur within and across splits. This tests new worlds, not held-out program structures. All generated tensors are integer CPU data before runner transfer.

## Learned interfaces

All four components are independently trained two-hidden-layer ReLU MLPs on concatenated one-hot fields. No component sees the permutation. There are **83,320 parameters** including the baseline.

| Component | Input → target | Width | Updates | Parameters |
|---|---|---:|---:|---:|
| encoder | one isolated surface token → semantic ID | 48 | 200 | 4,430 |
| core | four semantic IDs and feedback → tool, left digit, right digit | 160 | 1,200 | 40,662 |
| decoder | final returned digit only → answer class | 32 | 200 | 1,738 |
| direct | four semantic IDs → final answer, no calls | 160 | 1,200 | 36,490 |

`_trace` independently evaluates scalar reference programs. Core training and validation use two rows per world: feedback sentinel 10, then the expert first return. The summed per-case categorical losses supervise tool and ordered arguments; lookup ignores the right slot (`-100`). No final-answer gradient trains the core. The encoder uses flattened token pairs; decoder supervision is intentionally an identity code. Core and direct training use clean semantic IDs. At test both receive the frozen encoder's hard predictions, not clean IDs except in named oracle controls.

The runner selects each component by earliest minimum validation loss every 100 updates (AdamW, LR .003, zero decay, batch 128, gradient norm clip 1). Seeds 0, 1, 2 are replicates; 97 is the recovery pilot only. Use the shared deterministic T4 runner and its run metadata for hardware, timing, budget and recovery records. CPU mechanics check: `.venv/bin/python -m pytest -q tests/test_reasoning_tools.py`.

## Evaluation and controls

The same core runs twice. Each time it predicts all fields by argmax. The dispatcher receives only that action and the private table; it cannot inspect the instruction, trace or answer. The second invocation receives the actual first return, not an expert value. No code inserts the return into an argument slot for the learned policy. The decoder sees only the second return.

- `oracle_instruction`: bypass token errors with clean IDs; retain learned policy and decoder.
- `oracle_tools_instruction`: clean IDs and a hand-coded reference caller using live feedback, real tools and learned decoder. This checks the decoder and plumbing, not learned reasoning.
- `corrupt_return_1`, `corrupt_return_2`: add one modulo ten to only the specified return before its consumer. For a correct caller and decoder either intervention changes every answer because each second operation is bijective in its first argument.
- `disabled_tools`: do not execute either call; return zero both times. This checks the answer bottleneck, not the ability to learn a fallback.
- `direct_no_tools`: separate answer predictor with the same encoded instruction and no feedback. Hidden lookup answers are generally inaccessible from tokens; nested permutation lookup can have statistical biases. A gap alone does not establish general reasoning.
- `diagnostic_call_1_exact`, `diagnostic_call_2_exact` are **not final predictions**. For compatibility with accuracy scoring they emit the label when the learned rollout matches the expert tool and all required ordered arguments, otherwise `(label + 1) % 10`. Stage two compares against the original expert trace, so earlier errors can count again. A commuted addition can be semantically correct yet fail this ordered diagnostic. Do not interpret these streams as answer distributions.

The harness fixes two calls, exposes the stage through a sentinel, repeats the instruction, specifies the tool signatures and supplies expert traces during training. The program name determines the tool sequence; adaptivity is in the second argument construction, not conditional branching, tool discovery or learned stopping. There is no test-time teacher forcing, free-form language, long-horizon planning or cross-example memory.
