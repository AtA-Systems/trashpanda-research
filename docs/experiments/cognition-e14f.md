# 14F — The Closer: confirmatory single-component replacement

**Design v2 · 2026-12-17 UTC · proposed, not frozen or authorized.** [MS2](https://github.com/AtA-Systems/trashpanda/milestone/2) · [Roadmap](https://github.com/AtA-Systems/trashpanda/wiki/Cognition-Roadmap/a9ea806) · [14B–D protocol](cognition-e14-confirmation.md) · [Results](../../reports/cognition/e14pc/README.md) · [14E protocol](cognition-e14e.md) · [Offline plan](../../scripts/e14f_design.py)

**Decision proposed for approval before fitting:** a complete, audited PASS is sufficient to close MS2 as a proof of concept. Every other outcome leaves it open. This is a new prospective decision, not a revision of the failed 14D verdict. It is not permission to allocate compute, access old test examples, publish, or change a milestone.

**Claim at stake.** On four familiar-template symbolic tasks, can a separately trained bilingual system retain paired-answer performance after any one of its English or Spanish encoders or decoders is replaced, without training its partners? Test five new systems at the 14C budget. Require first-attempt manufacture **and** successful integration, not just success among selected replacements.

## Why this experiment

In 14D, two Spanish replacements failed. In the subsequent 14E validation study, repairing fact slot 1 values recovered all 408 original broken branching pairs across the two refits and introduced two other errors. Mask repair recovered none. That identifies a payload defect, not its optimizer-level cause. The stable learning-rate schedule passed both selected challenge seeds and lowered terminal local loss on 30/30 paired fresh fits (median relative reduction 72.1%). The original schedule also certified 30/30 fresh fits. This motivates a candidate recipe, **not** a claim that it is more reliable. The 14E certificate caught 10/10 fresh fits exceeding the individual break limit, but also rejected nine others. A miss here counts even if integration works.

Keep the original width, depth, objective, incumbent training and decoder schedule. Change only the **replacement encoder schedule** and add the prospective certificate. Do not repeat the resource comparison. 14C met engineering floors at matched compute; 14B did not at matched exposure. Both formal comparisons remain inconclusive. This design does not estimate a causal schedule advantage, certify a population reliability rate, or establish economic superiority. Repeated refits, different widths, double swaps, extension to other languages, and robustness to other wording are not closure gates. In particular, the 13D alternate-template failure stands.

## 1 · Fresh evaluation is a hard prerequisite

**2026-12-17 · [CPU feasibility audit passed](../../reports/cognition/e14f/README.md).** All tasks filled with the proposed seed and unchanged rules. An independent clean-source replay matched the aggregate commitments byte for byte. No new panel file was retained. The later one-time authorization for a blind historical ID export has been used; only the private ID projection may be used for membership replay. Inventory sign-off, runner verification, execution freeze and compute approval remain separate.

**Change from v1 (`bc264a9`), before any reservation or fit:** retain all four tasks as gates. Require new **A/B pairs only** on one-hop; keep complete quartets on early, late and lookup. This changes the one-hop form denominator and removes its edit diagnostics, not its paired or swap thresholds. It is not an exact 14D replication. Early/late alone would test two kinds of branching, not retention across the MS2 task set. Making lookup optional would also remove the non-graph task. No choice of tasks or denominator may depend on observed feasibility or scores after approval.

- Use the existing verified EN/ES training and validation bundle only (`e14_lock.POOLS`; `e14_stream.load`), with new deck orders. No earlier weights, optimizer states or selected parents. No new model selection. The validation slice used for certification is historically familiar, not a new test.
- Reserve **256 new base worlds per task** on one common panel across all models, routes and controls; 1,024 worlds, 3,584 questions. A/B ask different questions on the same facts and have different answers. Where present, a relevant edit of A returns B’s answer; an irrelevant edit preserves A’s answer. Template 0, original vocabulary, grammar, edit semantics and length limits. Branching keeps six edges, seven distinct entities, four labels with zero-based index sum 0 mod 4, and the original early/late split.
- **A seed is not an exclusion ledger.** Require an independently verified canonical fact-ID denylist (or equivalent membership service) covering prior scored/validation data, all 13D pools, all 89,728 14A reservations including the 14B–D panel, and any intervening studies. Keep pre-13D training exposure separate. Bind provenance, counts and digests to [v2.1](../../reports/cognition/e14a/support-v2.1.json) and the signed study inventory. Only exclusion IDs and aggregate proofs may cross that boundary, never old examples, predictions or answers. The published aggregate hashes alone do not permit membership checks. If absent, stop for separate approval of a blind ID-only export by a custodian. **Do not open or regenerate 14D**, including indirectly via legacy `prepare` routines.
- Use `query_data.fact_id` and the v2.1 rules in `e14_data.check` for quartets. For one-hop check two examples explicitly: same two outgoing facts and start, distinct single-label queries and answers, valid grammar and one shared ID. The old test checker requires four rows and must not be called on pairs. Base and any edit IDs must otherwise be distinct and globally unique across the panel (2,560 IDs). All three branching facts and each lookup base must also avoid pre-13D training. As in 14D, one-hop is a retention control; lookup edits may overlap **only** pre-13D training. Report exposure by role and joint lookup edit stratum. No overlap with 14F training or validation, even on controls.
- **CPU-only reservation before freeze or provisioning.** Published inventories leave 1,838 eligible one-hop facts (19 never historically trained) and 7,911 lookup facts (967 unseen) before any further exclusions. These are not counts of compatible triples. One-hop A/B needs one available fact per world, not a reciprocal swap and a third compatible edit. Lookup still needs 256 unseen bases with disjoint legal edits. Do not solve a maximum-packing problem: require a reproducible witness, not a maximum.
- **Exact draw order.** Pin CPython 3.13.18 and pinned `role_data`/`query_data` code. Visit `one`, `early`, `late`, `variables` in that order. Initialize one `random.Random(f'14F:17200:{task}')` per task. Each proposal calls `role_data.sample(rng, task, True)` once, then `role_data.intervene(rng, pair)` once unless `task == 'one'`, **before** any eligibility rejection. Keep sampled A/B and fact order verbatim: the sampler constructs edges in root-then-child order and lookup instructions in zipped sampled key/value order before its own shuffles. No sorting before rendering or second shuffle. Canonicalize only for membership. Reject exposure/ID collisions against the complete ledger and already accepted IDs; invalid semantics or tokenization is an audit error, not a redraw. Accept the first 256 eligible proposals per task in draw order, at most 1,000,000 proposals per task. Exhaustion means this sampler did not fill the panel, not mathematical infeasibility.
- Verify counts, IDs, semantics, tokens and exposure independently. Repeat in isolation; require identical per-task SHA-256 of concatenated `canonical_bytes(cases) + b'\n'` records in acceptance order (single LF delimiter) and identical SHA-256 of `canonical_bytes(flags)` per task, where `flags` is an acceptance-ordered list of Boolean pre-13D training membership lists, in base/relevant/irrelevant order (base alone for one-hop). Keep ordered test bytes inaccessible to fit workers. Commit only generator revision, ledger and reservation digests, counts, attempts and exposure summaries. Reveal no examples or model outcomes.
- **No fallback panel.** If any provenance, capacity, replay or disjointness check fails, report BLOCKED before training. No smaller denominator, new seed, changed topology, omitted control or relaxed exclusion without a separately reviewed design version.

## 2 · Fixed fit plan

Use software `f90a4261c8c8f9723967ab5fec7432af5340a151` and the 14E research baseline `55c1024f51f7f9e1b164e39f5d49fffd117469e5`. The design generator derives budgets from the pinned 14C/14D schedules, not their run identities. Proposed plan SHA-256 (`e14_lock.digest` of `plan`): `e8ef36783407c849570fe17a96ab997282a87273ad646b58c924fe8aec237ea3`. This is **not** the future execution seal.

| Order | Work | Per job | Total updates |
|---|---|---:|---:|
| 1–10 | For seeds 17000–17004 in order, fresh structured prefix then separate S continuation | 2,500 + 16,728 | 96,140 |
| 11–30 | For each parent in order, EN encoder, ES encoder, EN decoder, ES decoder | 8,364 routed | 167,280 |

Parent index `i=0…4`, role index `j=0…3`: refit seed `17100 + 4i + j`. Each parent starts from scratch. Keep the prefix reference decoder, transfer only its core and Anchor to S and continue its stream, not its optimizer. Freeze the core and Anchor. Train incumbent language modules with 14C S local losses, not end-to-end gradients. Encoder supervision is against Anchor input slots; decoder supervision uses ideal Anchor answer slots and canonical target strings.

- Batch 64, eight distinct A/B worlds per task, four shuffled directions per four ticks. Deck seed `100000 + job seed`; replay the parent's route seed and absolute clock for each refit (`e14_refit._Replay`), new decks at tick 2500. Encoder updates on matching source, decoder on matching destination. No partner gradients, predicted answers, downstream selection or feedback. Bind component, tokenizer, parent and prefix hashes. Identical wire and 256 internal width. Deterministic FP32 math SDPA, AdamW (.9,.999), weight decay .01, clip 1, peak .0003, 5% warmup, original grid 0 cosine except below.
- **Intentional schedule asymmetry.** Ask whether the new component can replace an installed 14C-style interface. Keep cosine on prefix, S incumbents and replacement decoders. 14E tested stable refits against cosine incumbents, not stable-trained parents. S uses local losses but clips gradients jointly across the active encoder and decoder (`e14_mod.loss`, `e14_worker.update`); changing encoder learning rates can change decoder updates too. Keep that training recipe fixed. A weak incumbent can still make this inconclusive if the aggregate gates fail; a single weak encoder does not automatically do so. Accept that risk rather than conditioning on strong parents. Do **not** claim homogeneous stable-to-stable interchangeability.
- **Only fresh encoders:** use `e14e_plan.rate(parent, 'stable', step)` on routed ticks. Stage length 16,728, `n=step−2500`. Linear warmup through n=837; hold peak through n=13,382; cosine to zero at n=16,728. This is a global route clock, not a compressed clock of 8,364 updates. Use the 14E baseline alignment + validity BCE; no worst-slot training penalty.
- Exactly 263,420 physical optimizer updates and 16,858,880 row presentations, not unique facts. Never stop, extend, replace or select by quality. The terminal state alone counts.

**14F-specific cadence.** 245 validation points and 110 durable boundaries including terminals, plus ten terminal certificate evaluations. Checkpoints are after the indicated absolute tick. Whole-budget comparison marks are unnecessary here (even 7,331, which was S's own 75% FLOP mark). Log loss, validation, routed counts, LR, sampler, exposure and resources. Before freeze, verify sparse vs dense checks preserve RNG, train/eval modes, batches, optimizer and final weights on non-test fixtures.

| Stage | Validation ticks | Durable ticks | Maximum work between saves |
|---|---|---|---:|
| Prefix | every 250 plus 625, 1875 | 250, 625, 1250, 1875, 2500 | 625 updates |
| S | 4000, 6000, 8000, 10864, 12000, 14000, 16000, 17000, 19228 | 4000, 8000, 12000, 16000, 19228 | 4,000 updates |
| Refit | 4000, 6000, 8000, 10864, 14000, 17000, 19228 | 8000, 14000, 19228 | 3,000 routed updates |

## 3 · Certification and one-time integration

For **each of 10 fresh encoders**, before seeing terminal integration, recompute `e14e_sweep.local` in eval mode against its own frozen Anchor on the first 32 validation quartets per task, A/B only (256 inputs per encoder). Record all task losses, valid counts and slot means. Use `e14e_plan.certified` unchanged:

1. Mean of four task losses **<0.001**. Each uses per-example mean feature MSE across gold-valid slots plus BCE on all validity logits.
2. Maximum task × valid-slot mean feature MSE **<0.005**, averaging only over examples where that slot is valid.
3. **Zero** thresholded validity errors (`logit >= 0`).

No rounding. A finite miss is a scientific result, never a reason to reroll. Lock all certificate measurements and decisions with **all 30 terminal receipts** before opening the new panel. Score every planned replacement, including rejected ones. No partner-informed rescue. Calibrate each incumbent and fresh language decoder on all 16 ideal symbols as in 14D; record exact form and exhaustion separately. The original reference decoder calibration is diagnostic.

Per parent score **21 paths**: four incumbents (EN→EN, EN→ES, ES→EN, ES→ES), the corresponding four source-encoder swaps and four destination-decoder swaps, plus structured→original, structured→four language decoders and four text encoders→original. Reuse the incumbent results; never replace two roles. Use `e14_swap` routing, verify active modules and disjoint storage, tokenizer identity, before/after hashes and rollback. Greedy eight-token ceiling, no task identifiers, answer constraints or gold solver inputs on language paths. Exhaustion fails meaning and form. A single correct semantic ID and exact requested-language form are measured separately. Total: 376,320 path-question outcomes excluding calibration. The 14F scorer and reducer must index by task arity: two masks (A/B) per one-hop channel, four elsewhere, each 256 bits. Store the paired mask for all tasks and the all-four mask only where defined. No duplicated rows, fictitious edits, implicit successes or reuse of hard-coded quartet offsets. The **validation** bundle remains unchanged.

### Evidence binding before any quality verdict

1. Bind the execution manifest (including plan, validation slice and panel commitment) to each of 30 unique job identities and terminal checkpoint SHAs. Reject wrong key sets, stages, terminal ticks, dependencies, roles, languages, seeds, histories or optimizer counts. Recompute module identities at publication and independent terminal load. For **14F** use `training.weight_hash` (SHA-256 of `weight_bytes`) for `component_sha`, Anchor, core, original decoder and all comparable partner weights. Historical `e14_refit.module_sha` hashes a different serialization: never compare it directly or silently substitute it. Record separately as `legacy_module_sha` only if needed. A whole-checkpoint SHA is not a module identity.
2. Before scoring, for each encoder issue one certificate containing job and parent keys, refit checkpoint SHA, parent terminal SHA, Anchor, tokenizer and component digests, manifest and validation-slice digests, full group/slot measurements and the Boolean. Recompute the terminal gate from finite, dimension-checked per-task losses, slot means, valid counts and validity errors. Do not trust a supplied aggregate or Boolean. Bind `e14_lock.digest(certificate)` into the refit seal entry; decoders must have null certificate digests. The outer seal covers the manifest, exact terminal inventory, prefix/parent/component maps and all ten certificate digests. No circular certificate→seal dependency.
3. Require matching claim, manifest, seal, panel, parent and applicable checkpoint identities on both score scopes. The replacement envelope includes `refit_checkpoints` keyed by `encoder-fresh-en`, `encoder-fresh-es`, `decoder-fresh-en`, `decoder-fresh-es`; record the SHA of each file actually loaded. Join every active incumbent and control to the sealed parent/prefix map, not just to another score; match all fresh partners by planned role and language to sealed checkpoint, component, Anchor and tokenizer identities. Match the encoder certificate to that **same** entry and the scored weights. Check before/after hashes and route traces. Reconstruct the joins and certificate decisions independently offline. Missing, malformed, stale, duplicated or mismatched evidence is **INVALID/INCOMPLETE**, not a gate miss. The planner's `check_refit_link` illustrates only the per-refit join; it is not an execution verifier.

## 4 · Decision sheet

Paired success = A **and** B semantically correct. All-four, where defined, also requires both edits. For each task, route, swapped role and system let `I` and `R` be the incumbent and replacement paired masks. Count `popcount(I & ~R)` over **all 256 worlds**; never net against fixes. Average equally across the five systems within a cell. Never pool away a task, direction or role. Use exact counts, not rounded percentages.

| Gate | Required in every applicable cell | Exact boundary |
|---|---|---:|
| Structured→original, per task | Mean paired ≥97% | ≥1,242 / 1,280 |
| Incumbent and swap, per task × path | Mean paired drop from structured ≤5 pp | ≤64 fewer / 1,280 |
| Incumbent, per task × source | Same-language minus cross-language paired ≤2 pp | ≤25 fewer / 1,280 |
| Incumbent and swap, per task × path | Mean requested-language form ≥99% over actual outputs | One-hop ≥2,535 / 2,560; others ≥5,069 / 5,120 |
| Incumbent and fresh language decoders | Ideal semantic calibration, every decoder | 16/16 each |
| Fresh encoders | All first attempts pass the three local checks | 10/10 |
| Each swap, per task × direction × role | Mean broken ≤2% | ≤25 / 1,280 |
| Each swap, same cell per parent | Individual broken ≤5% | ≤12 / 256 |
| Frozen partners | No unauthorized changes or aliasing | Zero |

Apply in order. Record **all** observed violations even when an earlier gate determines the verdict.

1. Missing/partial evidence, unresolved scoring claim, invalid state, contamination, nonfinite values, changed partners or protocol drift → **INVALID/INCOMPLETE**, no acceptance. Do not turn infrastructure loss into a model result.
2. Complete valid evidence but any structured or incumbent prerequisite fails (including incumbent decoder calibration) → **INCONCLUSIVE** for replacement; report the failed prerequisite.
3. Otherwise any certificate, fresh decoder calibration or swap performance miss → **FAIL**. In particular, 9/10 certificates with perfect integration still fails; 10/10 with one 13-break cell also fails.
4. Otherwise → **PASS**. Following independent evidence verification, recommend recording MS2 complete for this scope, retaining the historical failures and inconclusive comparisons. No new performance hurdle after unsealing.

Publish a decision table with counts for all 32 swap cells and 160 parent-level cells, each incumbent and control, retained/broken/fixed/still-wrong transitions, conditional break rates (undefined if no incumbent successes), all-four and individual edit masks where applicable (one-hop: not measured), form and exhaustion. Report all attempts first, then certified-only diagnostics, identifying rejections that would have integrated and certified failures. Include per-parent results, variation and leave-one-parent-out sensitivity, not an alternate verdict. All-four, auxiliary paths and latency are descriptive, not hidden vetoes. Five parent blocks share worlds; 10 encoders and 160 cells are not independent population replicates.

## 5 · Resources, recovery and release

**Budget proposal: one Tesla T4, five hours maximum elapsed and aggregate, stop early.** No previous authorization carries over. Repriced serial scenario: **2.968 hours (~2 h 58 min)**, not a measured 14F runtime. At 1.32 units/h, ~3.92 units nominal or 6.60 at cap if the rate holds. Recheck before any approved run.

| Timing basis | Seconds |
|---|---:|
| [Historical trace](../../reports/cognition/e14pc/evidence.json.gz): scoped parent jobs + refits/seal | 7,597.92 + 5,039.02 |
| Historical score setup including one restore + incumbent claims + replacement phase + release | 78.16 + 302.31 + 296.14 + 3.72 |
| Remove logged publication and validation seconds for omitted ticks only | −2,334.25 − 1,139.22 |
| Planning allowances, not measurements: cold startup (replaces old 18 s), forced restart, ten local certificates | 300 + 120 + 100 |
| Four additional cold parent restores at 80 s each | 320 |

Retain historical scoring overhead including profiling as a proxy; take no time credit for fewer one-hop questions. The remaining ~122 minutes cover variance, additional restores, recovery and shutdown, not extra attempts. Less frequent saves increase replay exposure; retain the cap and stop early.

- Before allocation: approve scope, rules and budget separately; finish CPU support audit and reserve the new panel. Freeze immutable study-specific software/research commits, protocol, jobs, training bundle, environment, model/route/optimizer identities, reservation proof, score key set and evidence schema. Verify the actual 14F implementation on synthetic fixtures: ID leakage, mixed arities, wrong route, substituted module, stale/rebound certificate, exact count boundaries and off-by-one failures (both incumbent and swap, including one-hop form), rejected certificate with perfect swaps, weak incumbent, corruption, interrupted restore and duplicate-claim refusal. Do not reuse 14D controller identities or relax its guards. The design script is not a training or scoring runner.
- Require noninteractive durable storage write/read/delete verification and disk headroom. Record a single new deadline **before provisioning**; charge setup, waits, transfers, replay and release. Pin the verified 14E stack (Tesla T4, driver 580.82.07, Python 3.13.18, Torch 2.14.1+cu130, CUDA 13.0, transformers 5.24.1) or review any drift before training. Publish immutable complete states and verify remote bytes before acknowledgment. Force a fresh-process restore at the first planned prefix save (250); validate optimizer layout, model, RNG, stream, stage, history, identity and clock. No extra fit.
- One writer and an independent release monitor. Recover only from the last verified boundary; reconcile pending identical bytes first. Verify prior assignment released before replacement, bounded transient retries (at most three total with backoff), no repeated consent. Log replay cost. Protect 30 minutes for scoring/release: if fits are not sealed by then, stop incomplete without panel access. End compute at least 180 seconds before cutoff. Verify release and zero active billing.
- After sealing, verify the common panel commitment. Use ten durable exclusive score claims (incumbent and replacement scopes × five parent keys), each bound to seal and panel before dispatch, plus worker-side replay protection. All incumbents first. Never repeat an unresolved claim, substitute a partial score or retry for quality. Archive signed/digested receipts, certificate inputs and masks, transitions, manifests, outcomes, recovery events and timing. Verify offline without panel access. Report failures and costs even if the milestone remains open.

### Implementation status

[Portable runner and evidence contract](cognition-e14f-runner.md) describes the synthetic CPU preflight, fit and score workers, claim barriers and offline verifier. It does not change the v2 job plan or decision thresholds. A live controller, operational audit, sign-off, freeze and authorization remain separate.

### Reproduce the design only

From the recursive research checkout with its pinned dependencies:

```sh
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m scripts.e14f_design
python -m pytest -q tests/test_e14f*.py tests/test_e14e*.py tests/test_e14_d_decision.py tests/test_e14_swap.py
```

This reconstructs the proposed job ledger, check/save positions, LR fingerprints and historical timing estimate. It does not certify split feasibility, build a test panel, train, score or authorize a run.
