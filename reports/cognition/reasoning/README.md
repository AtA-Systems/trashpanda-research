# Reasoning and tool use — experiments 7–11

The strongest result is that one independently trained core used a calculator
and a private lookup table in sequence, with a verified dependency on the first
return. The strongest limitation is that it was told which two-step program to
execute. The graph studies show where computation occurs and which components
can be replaced, not that the system discovered the traversal algorithm.

| Experiment | Main result | What limits the conclusion |
|---|---|---|
| [7 · Isolation](isolation/RESULTS.md) | 100% through six hops after training on 1–3; broken bindings 6.89% | Fixed equality also reached 100%; loop and length supplied. |
| [8 · Interface swaps](modalities/RESULTS.md) | All nine input/output combinations reached 100% with one reader per seed. | Ten predefined classes, segmented inputs and output selection. |
| [9 · Core upgrade](upgrade/RESULTS.md) | 11.36% → 100% with unchanged endpoints. | Repeated attention is tailored to this task; a flat MLP is not. |
| [10 · Tool calls](tools/RESULTS.md) | 24,576 exact calls; 100% answers vs 31.03% without tools, or 91.93% without tools on arithmetic alone. | Action labels and a fixed two-call schedule; private information unavailable to the direct model. |
| [11 · Joint training](monolith/RESULTS.md) | Separate 100%, identical joint graph 10.73%, continuous joint variant 100%. | Equal parameter and update counts, not equal supervision or FLOPs. |

## Execution and verification

[Protocol, limitations and reproduction](../../../docs/experiments/reasoning.md).
Five plans were frozen before training. Each study used a fresh-process recovery
pilot (97), three independent training seeds (0–2) and 4,096 test cases per seed.
Models were not transferred between studies. All five pilots passed on one Tesla
T4 (PyTorch 2.14.1+cu130, CUDA 13.0). The single allocation including setup,
recovery checks, training, evaluation and receipt verification lasted about
9½ minutes of a shared four-hour limit. The observed balance changed from
869.00 to 868.88 compute units at release; this is not a final invoice. The
session was terminated and zero active assignments confirmed.

For each study we regenerated the plan and data hashes, checked publication
receipts and completion digests, reconstructed test answers, checked validation
selection and recomputed per-seed and per-group scores. Tool calls were replayed
against regenerated private tables. Each report links its raw results and paired
statistics. The intervals describe test-case variation, not new training seeds.

**Next question:** can a core decide whether to call a tool, choose the next
operation from a live result and stop on its own? Hold out entire program
structures and score unnecessary calls as well as final answers. This requires
no persistent memory.

**Follow-up:** [10B — learned stopping and tool routing](autonomy/RESULTS.md)
tested this question in a separate T4 allocation. It replaces the two-call
schedule with a supervised local stop decision, not open-ended planning.

[10C — goal-directed tool selection](planning/RESULTS.md) removes operation
instructions and compares imitation, reward-only training and a hybrid. All
three learned to navigate to a goal; repeated swaps explain the clean failures.

[10D — predicting consequences](lookahead/RESULTS.md) compares one- and two-step
forecasts against the frozen 10C policies, exact dynamics and a retry control.
