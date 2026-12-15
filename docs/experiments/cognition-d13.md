# COG-EXP-013D · Independent language integration · freeze v1

2026-12-15 UTC · [M2 #97](https://github.com/AtA-Systems/trashpanda/issues/97) · [Proposal v2](https://github.com/AtA-Systems/trashpanda/wiki/COG-EXP-013D) · [Input identities](d13-inputs.json).
Research base `42fe325d0ca0e4483ebc9d18d190f55240ffe246`, software `f90a4261c8c8f9723967ab5fec7432af5340a151`. The decision is whether to propose 13E, not whether general translation, interchangeability or scaling works.

## Population and independence

Restore the three private `13100..13102-separate.pt` 13B2 bundles at step 10000 against the archived plan, optimizer and [seals](../../reports/cognition/query-roles-redo/10000/seals.json). This is a post-13B2 choice. Keep the whole reference frozen, including original tokenizer/decoder, positions, masks, BankedAnchor and eight-step core. Compare model and contract identities before fitting, before scoring and afterwards. No selection by seed or step.

`d13_data.generate`, seed 13400, draws in order test (256), validation (128), English train (512), Spanish train (512) base worlds **per group**: one hop, early then late two-hop branches, three-key lookup. Use 13B's two-hop test-only label residue. For each world A/B change query, relevant edit switches A to B's answer, irrelevant edit preserves A. Enforce canonical sorted facts (including both edits) unique across all pools, excluding historical scored, validation and calibration worlds through 13B2 and 13C2. Same worlds across seeds and evaluation paths. No bilingual pairing during training.

Finite audit: 16,896 unique fact sets. Of 9,408 one-hop and 18,816 lookup possibilities, 1,170 and 1,433 respectively are excluded by scored/history filters; just 334 and 3,465 also avoid historical training. **All test bases** avoid both. Prior training alone is not a scored exclusion: full one-hop held-out isolation from it would need 1,152 sets. Of 512 one-hop test edits, 497 occurred in previous training streams, as did 381/384 one-hop validation sets; other held-out tasks have zero such overlap. Interpret one-hop edit robustness accordingly. Training pools may reuse historical training-only sets but never each other's facts. Rejection sampling, not an exhaustive population estimate.

## Fits

For each parent s initialize fresh upstream TextEncoder EN/ES then TextDecoder EN/ES with seeds `10*s + (0,1,2,3)` respectively. Only the current module is optimized (1,166,337 parameters per encoder, 1,150,521 per decoder). FP32 deterministic algorithms, AdamW lr 0.0003, weight decay 0.01, default betas/epsilon, global norm clip 1, no schedule. Validate every 250 including terminal; no early stopping. No partner updates, core outputs or answer gradients.

* Encoder: 5000 updates each. Draw 8 distinct base worlds/group/update from the respective language pool and one uniform member per world, resampling across updates (`Random(10000*fit_seed + one_based_step)`), batch 32. Template 0 only. Target one frozen BankedAnchor call on ordinary unshifted fields (0…n−1, 16…16+n−1); valid-slot alignment MSE plus unit mean validity BCE on all 32. No field recovery or row insertion. Validate loss on all 2048 validation examples, batch 64.
* Decoder: 1000 updates each on the same 16 detached gold Anchor answers, teacher-forced nonpadding next-token CE, batch 16. At validation record loss and greedy calibration on all 16. This is memorization/calibration, not generalization. Fresh grammar `13D-v1`: Template 0 input productions, declared symbol alphabets and canonical output phrases only. `The destination is e4.` / `El destino es e4.` for entities; `The value is v3.` / `El valor es v3.` for values. Six tokens including BOS/EOS; maximum input 32. No unknowns in either rendering. Keep decoder limit 8. Exactly one standalone lowercase e/v decimal ID occurrence in range 0…7 is required for fresh semantics; exact canonical phrase for emitted ID (case and punctuation included) for fidelity, irrespective of correctness. Original requires exact bare gold ID. Exhaustion fails both.

## Single terminal evaluation

Seal all 12 fits first. Test structured → original first; stop if weak. Then complete structured/EN/ES × original/EN/ES for Template 0. Score only text inputs again with Template 1 on matched worlds. No training, tuning, selection or gates on that wording. Encoder inference uses tokens only, logits ≥0 with argmax fallback if empty. Keep per-slot target/raw/used masks, missing/spurious indices, exactness, fallback and valid-slot alignment by bank as diagnostics. No parser or target information enters learned inference.

Per task/path/seed report A and B individually and averaged, quartet mean, A+B, A+relevant, A+irrelevant and all four correct (world fractions); exhaustion and fresh fidelity over all four outputs. Equal-weight seed means, individual seeds and range. Paired losses = reference minus path, same minus cross output, familiar minus reordered wording. Descriptive 95% normal intervals (mean ±1.96 sample SD/√256 over matched worlds after seed averaging), conditional on fits, no multiplicity correction or significance decisions.

All gates use unrounded Template 0 point estimates, **every task**: structured → original A+B ≥97%; each of four text → fresh paths loses ≤5 percentage points A+B from that reference; cross penalty ≤2 points per input language; each fresh output path including structured inputs ≥99% fidelity. Require 16/16 terminal gold semantics individually for all six decoders, unchanged identities and full budget. Calibration failure retains diagnostics. No gate on all-four or isolated losses. Pass proposes 13E; otherwise inspect text → original, structured → fresh and composed paths separately. Weak reference means revisit comparability first.

## Resources, recovery, reproduction

Authorized change from draft: **one T4, four hours inclusive**, not two, no extension. 36,000 fit updates. Prior T4 13B2 completed 18,000 more expensive recurrent updates with transfers in 3400 s; even at that rate the training projection leaves >2 h for generation, validation, transfers, scoring and shutdown. Not a guarantee. Controller starts deadline before allocation, verifies storage noninteractively, enforces outer timeout with shutdown reserve. Isolated pilot seed 134, artificial self-loop outside support, verifies checkpoint transport and exact next-update replay before fits. Discard it. Abort on contamination, drift, numerical or replay failure. At each completed seed save and reload all four terminal states (optimizer, RNG, deterministic stream position, curve, seals and plan). Verify durable transfers before advancing. No in-seed restart or silent repeats. Only verified completed seed prefixes can be restored with `--resume DIR` before scoring, same plan and deadline. Mark scoring start durably before test; never rescore. Report any interruption and lost work. Incomplete means no smaller substitute.

From recursive checkout with upstream test dependencies:

```sh
export PYTHONPATH=src:. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m pytest -q tests/test_d13_*.py
# Only with separate authorization, three private bundles, durable output and external deadline:
timeout "$REMAINING" python -u -m scripts.run_d13 --parent "$BUNDLES" --output "$NEW_DIR" \
  --revision "$(git rev-parse HEAD)" --deadline "$ORIGINAL_UNIX_DEADLINE" --seconds "$REMAINING"
```

For remote storage `--stream` uses the archived 13B2 framed SHA-256 transfer and verified receipt protocol, generations 1 (pilot), 2–4 (independent seed archives), 5 (scoring lock and seals), 6 (results). Retain every seed, not just the last. No specific infrastructure required for offline verification.
