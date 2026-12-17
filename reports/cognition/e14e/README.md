# 14E — encoder failure localization and refits | 2026-12-17 UTC

**Exploratory validation only.** No sealed test access or retrospective 14D pass. [Protocol](../../../docs/experiments/cognition-e14e.md) · [Per-fit counts](results.json) · [Follow-up](../e14f/results.md). Research revision 55c1024f51f7f9e1b164e39f5d49fffd117469e5, software f90a4261c8c8f9723967ab5fec7432af5340a151. Frozen plan SHA-256 9b350055b61440f98842436095c06b4bfd7a42c1437d550e167fdee83acca0e2.

## What actually broke

CPU intervention on five archived parents and ten refits. The two failed Spanish encoders put 99.59–99.63% of summed valid-slot MSE in zero-based fact slot 1 on early/late branching tasks with zero mask mistakes. Across both decoders, all 435 incorrect A/B answers used edge 1 (435/652 errors when used, 0/1,396 otherwise). These are validation questions, not the original test counts. Pair failures below count each world once per destination and task, 512 per row; the two destinations are correlated.

|Parent|Refit|Anchor value repair|Incumbent value repair|Mask repair|Slot 0 control|Reverse value transfer into incumbent|Incumbent|
|---|---:|---:|---:|---:|---:|---:|---:|
|14000|184|0|0|184|183|182|0|
|14002|224|2|2|224|228|229|0|

Slot 1 value repair recovered all 408 original broken pairs and introduced two new errors. Reverse transfer caused 411 failures. This localizes the functional defect to the slot payload. Attention differences are associative; neither a conditional-mean collapse nor a particular training trap was established. Oracle repairs are not deployment options.

## Fresh paired refits

Seeds 16000–16029, three per language per parent, five parent blocks 14000–14004. All attempts integrated with frozen partners regardless of certification. First 32 validation worlds/task A/B for terminal local gate (loss <0.001, max task-slot MSE <0.005, zero validity errors); remaining 96/task for four-question integration through both decoders. Both subsets historically familiar. Individual flag = >5% previously correct pairs broken as fraction of 96 worlds in any cell. Means below are maxima across task/destination cells of the arm mean % broken, pooling source languages. Compare with 2%. Certified-only denominator equals certified count.

|Arm|Certified EN + ES|Unflagged all|Unflagged certified|Max mean all / certified %|Rejections by parent in order|Worst slots among rejections|
|---|---|---|---|---|---|---|
|Baseline|15+15|30/30|30/30|0.208 / 0.208|0,0,0,0,0|–|
|Stable|15+15|30/30|30/30|0.174 / 0.174|0,0,0,0,0|–|
|Depth|14+15|30/30|29/29|0.139 / 0.144|0,0,0,0,1|1|
|Worst-slot|13+10|28/30|23/23|1.111 / 0.181|2,0,2,0,3|4,5,16,17×4|
|Narrow|12+7|22/30|19/19|11.181 / 0.110|3,3,1,3,1|0×2,1×3,16×2,17×4|

No fresh baseline failed, so no fresh rescues were possible. Relative to each seed's baseline, stable/depth/worst/narrow respectively lost 0/1/7/11 certificates and introduced 0/0/2/8 downstream flags. Only baseline, stable and depth reached ≥29/30 certificates. Stable held peak LR until 80% and reduced loss in 30/30 matched comparisons (median relative reduction 72.09%). This shows better alignment, not superior fresh reliability. Narrow used width 128 vs 256 with the same wire and update budget, not equal FLOPs. Seven Spanish and one English narrow fit exceeded the individual limit. Seeds/decks differ across languages; no intrinsic language effect established.

The gate caught 10/10 fresh flagged fits, rejected 9 more that stayed within limits, and passed 131/150. No certified fresh fit broke more than one pair per cell. Descriptively, loss alone at the frozen threshold also caught all 10, rejecting 17 rather than 19; the extra slot criterion rejected two unflagged fits and no validity error occurred. Do not recalibrate on this sample. The 150 fits reuse seeds, partners and worlds; zero observed certified failures is not a general guarantee.

## Separate known-failure challenge

Spanish seeds 15001 and 15009 only. Stable and depth each certified both and broke at most 0 and 1 pair per cell respectively by seed. Worst-slot certified 15001 (0 breaks), rejected 15009 (slot 17; up to 18/96 breaks). No original baseline replay. The challenge is enriched and cannot estimate ordinary rates. Recommend stable schedule for fresh confirmation; separately test it at reduced width, which 14E did not do. Keep local and downstream checks independent.

## Audit and budget

One Tesla T4 at a time, driver 580.82.07, torch 2.14.1+cu130, CUDA 13.0, Python 3.13.18, transformers 5.24.1. Batch 64, 8,364 routed updates per fit, 1,304,784 retained updates. Window started 03:17:31, final release 11:49:27 (8h31m56s elapsed of 18h; allocation-to-release intervals total ~8h20m including setup, not measured GPU utilization). CLI confirmed no sessions, zero active assignments and 0.00/hr; balance 831.68 to 820.83. No budget renewal.

Initial wrapper error before worker dispatch corrected; planned first-fit external restore at 2504. Two interruptions: controller and guard disappeared on 16010 depth; SSH disconnected on 16023 stable. Released before replacement and resumed from verified 10864 each time. Replayed metrics matched through 17000 and 14000 respectively. 3,068 + 1,568 observed repeated updates, at most 8,364 total including unobserved work. No terminal repeat or quality retry.

Verified all 15 input hashes, five diagnostic digests, frozen package and plan, 156 unique terminal receipts in plan order, history and mask consistency, 313 publication SHA matches against journals with no pending stages, and nine passing 14E tests. Verification is against local receipts and read-back records, not a second download of every archived boundary. The public table omits checkpoint identities and raw histories. Stable was tested prospectively in 14F; that study failed its all-attempt gate.
