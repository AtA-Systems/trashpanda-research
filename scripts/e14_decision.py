"""14B/C terminal decisions from scored masks only. Run with BLAS threads set to one."""
import re

import numpy as np

from scripts import e14_lock, e14_precision as precision

ENDPOINTS = ('C', 'P')
ARMS = ('S', 'J', 'M', 'M+', 'J0')
TASKS = ('early', 'late', 'variables', 'one')
ROUTES = ('en-en', 'es-es', 'en-es', 'es-en')
QUESTIONS = ('a', 'b', 'relevant', 'irrelevant')
METRICS = precision.METRICS
FIELDS = METRICS + QUESTIONS + ('a_relevant', 'a_irrelevant', 'form', 'exhausted')
W = 256
N = 5
DRAWS = 50000
SEED = 14916


def _keys(obj, expected):
    if not isinstance(obj, dict) or obj.keys() != set(expected):
        raise ValueError(f'Expected exactly {expected}')


def _masks(obj, expected):
    _keys(obj, expected)
    if any(not isinstance(v, str) or not re.fullmatch('[0-9a-f]{64}', v) for v in obj.values()):
        raise ValueError('Expected 256-world lowercase hex masks')
    return {k: int(v, 16) for k, v in obj.items()}


def _cell(cell):
    _keys(cell, FIELDS + ('bits', 'form_bits', 'exhausted_bits'))
    bits = _masks(cell['bits'], QUESTIONS + METRICS)
    form = _masks(cell['form_bits'], QUESTIONS)
    exhausted = _masks(cell['exhausted_bits'], QUESTIONS)
    if any(exhausted[q] & (bits[q] | form[q]) for q in QUESTIONS):
        raise ValueError('Exhausted output scored as correct or canonical')
    if (bits['paired'] != bits['a'] & bits['b'] or
            bits['all_four'] != bits['paired'] & bits['relevant'] & bits['irrelevant']):
        raise ValueError('Inconsistent quartet masks')
    bits.update(a_relevant=bits['a'] & bits['relevant'], a_irrelevant=bits['a'] & bits['irrelevant'])
    counts = {k: v.bit_count() for k, v in bits.items()}
    counts.update(form=sum(map(int.bit_count, form.values())),
                  exhausted=sum(map(int.bit_count, exhausted.values())))
    if any(type(cell[k]) is not int or cell[k] != v for k, v in counts.items()):
        raise ValueError('Cell counts disagree with masks')
    return bits


def _strata(exposures):
    full = (1 << W) - 1
    out = {}
    for task in TASKS:
        masks = _masks(exposures[task], ('base', 'relevant', 'irrelevant'))
        if task in ('early', 'late'):
            if any(masks.values()):
                raise ValueError('Exposed branch')
            continue
        strata = {}
        for role, mask in masks.items():
            strata[role + '_exposed'] = mask
            strata[role + '_unexposed'] = full ^ mask
        if task == 'variables':
            if masks['base']:
                raise ValueError('Exposed lookup base')
            r, i = masks['relevant'], masks['irrelevant']
            strata.update(neither=full ^ (r | i), both=r & i, relevant_only=r & ~i, irrelevant_only=i & ~r)
        out[task] = strata
    return out


def _panel(results):
    jobs = [j for j in e14_lock.jobs() if j['arm'] != 'prefix']
    _keys(results, [j['key'] for j in jobs])
    seeds = sorted({j['seed'] for j in jobs})
    # Preserve seed-level counts and LSB-first world pairing without loading torch.
    shape = (len(ENDPOINTS), len(ARMS), N, len(TASKS), len(ROUTES))
    counts = np.empty((*shape, len(FIELDS)), dtype=int)
    hits = np.empty((*counts.shape[:-1], W, 2), dtype=np.int8)
    exposures = None
    controls = {}
    for j in jobs:
        result = results[j['key']]
        _keys(result, ('cells', 'exposures'))
        _keys(result['cells'], TASKS)
        _keys(result['exposures'], TASKS)
        if exposures is None:
            exposures = result['exposures']
            strata = _strata(exposures)
        elif result['exposures'] != exposures:
            raise ValueError('Unmatched exposures')
        e, a, b = ENDPOINTS.index(j['endpoint']), ARMS.index(j['arm']), seeds.index(j['seed'])
        for t, task in enumerate(TASKS):
            cells = result['cells'][task]
            _keys(cells, ROUTES)
            for d, route in enumerate(ROUTES):
                cell = cells[route]
                bits = _cell(cell)
                counts[e, a, b, t, d] = [cell[k] for k in FIELDS]
                for m, metric in enumerate(METRICS):
                    raw = bits[metric].to_bytes(W // 8, 'little')
                    hits[e, a, b, t, d, :, m] = np.unpackbits(np.frombuffer(raw, np.uint8), bitorder='little')
                for label, mask in strata.get(task, {}).items():
                    record = controls.setdefault((e, a, task), {}).setdefault(label, dict(worlds=mask.bit_count()))
                    for k, v in bits.items():
                        record[k] = record.get(k, 0) + (mask & v).bit_count()
    return seeds, counts, hits, controls


def _rates(row):
    return dict(zip(FIELDS, row.tolist(), strict=True))


def _endpoint(e, counts, hits, controls, blocks, conditional, width):
    # All fields are percentages. Form/exhaustion count four outputs, not quartets.
    rates = counts * (100 / W)
    rates[..., -2:] /= 4
    cells = rates.mean(axis=1)
    branch = rates[:, :, :2].mean(axis=(2, 3))
    arms = {}
    for a, arm in enumerate(ARMS):
        arms[arm] = dict(
            branch=_rates(branch[a].mean(axis=0)), by_seed=[_rates(row) for row in branch[a]],
            cross_language_penalty_pp=_rates(cells[a, :2, :2].mean(axis=(0, 1)) -
                                             cells[a, :2, 2:].mean(axis=(0, 1))),
            cells={task: {route: dict(mean=_rates(cells[a, t, d]),
                    by_seed=[_rates(row) for row in rates[a, :, t, d]])
                    for d, route in enumerate(ROUTES)} for t, task in enumerate(TASKS)},
            control_strata_counts={task: controls[e, a, task] for task in TASKS[2:]})

    failures = []
    for m, floor in enumerate((95, 90)):
        value = arms['S']['branch'][METRICS[m]]
        if value < floor:
            failures.append(dict(metric=METRICS[m], value=value, minimum=floor))
    for t, task in enumerate(TASKS):
        for d, route in enumerate(ROUTES):
            form = float(cells[0, t, d, FIELDS.index('form')])
            if form < 99:
                failures.append(dict(task=task, route=route, metric='form', value=form, minimum=99))
            for a, arm in enumerate(precision.COMPARATORS, 1):
                for m, metric in enumerate(METRICS):
                    delta = float((counts[a, :, t, d, m] - counts[0, :, t, d, m]).sum() * 100 / (N * W))
                    if delta > 5:
                        failures.append(dict(task=task, route=route, comparator=arm, metric=metric,
                                             delta_pp=delta, maximum=5))

    contrasts = {}
    for k, label in enumerate(precision.LABELS):
        a, m = 1 + k // 2, k % 2
        diffs = hits[a, ..., m] - hits[0, ..., m]
        by_seed = blocks[:, k]
        mean = float(by_seed.mean())
        lo, hi = max(-100., mean-width), min(100., mean+width)
        margin = float(precision.MARGIN[k])
        decision = 'competitive' if hi <= margin else 'inferior' if lo > margin else 'inconclusive'
        contrasts[label] = dict(delta_pp=mean, lower=lo, upper=hi, margin=margin, decision=decision,
            by_seed=by_seed.tolist(), between_sd=float(by_seed.std(ddof=1)),
            leave_one_out=((by_seed.sum()-by_seed)/(N-1)).tolist(), world_only_sd=float(conditional[k]),
            discordance={task: {route: dict(x_only=(diffs[:, t, d] == 1).sum(axis=1).tolist(),
                                              s_only=(diffs[:, t, d] == -1).sum(axis=1).tolist())
                          for d, route in enumerate(ROUTES)} for t, task in enumerate(TASKS)})
    failed = [k for k, v in contrasts.items() if v['decision'] == 'inferior']
    unresolved = [k for k, v in contrasts.items() if v['decision'] == 'inconclusive']
    descriptive = {f'{x}-{y}': _rates((branch[ARMS.index(x)] - branch[ARMS.index(y)]).mean(axis=0))
                   for x, y in [('M+', 'M'), ('J', 'J0'), ('J0', 'M'), ('J', 'M+'), ('J0', 'S')]}
    return dict(arms=arms, contrasts=contrasts, descriptive_branch_pp=descriptive,
                engineering_failures=failures, engineering_pass=not failures, failed=failed,
                unresolved=unresolved, competitive=not (failed or unresolved or failures))


def analyze(results):
    """JSON-ready report. All seed-indexed lists follow seeds, including omissions.

    Control stratum counts pool 5 blocks × 4 routes per world. Penalty is
    same-language minus cross-language on branches. Positive Δ favors X.
    """
    seeds, counts, hits, controls = _panel(results)
    # Average matched directions before resampling; keep both endpoints in one draw.
    diff = (hits[:, 1:4, :, :2] - hits[:, :1, :, :2]).mean(axis=4) * 100
    x = diff.transpose(2, 3, 4, 0, 1, 5).reshape(N, 2, W, 2, 6)
    _, _, conditional = precision.bootstrap(x, np.random.default_rng(SEED), DRAWS)
    blocks = x.mean(axis=(1, 2))
    width = precision.fallback(N, W)
    report = dict(primary='C', secondary='P', seeds=seeds, worlds_per_task=W,
                  branch_tasks=list(TASKS[:2]), rates='percent', delta_pp='comparator minus S',
                  cross_language_penalty_pp='same minus cross on branches',
                  control_predictions_per_world=N * len(ROUTES),
                  confidence=dict(method='bounded differences', family_size=6, alpha=precision.ALPHA,
                                  width_pp=width, bootstrap='diagnostic only', draws=DRAWS, seed=SEED))
    for e, endpoint in enumerate(ENDPOINTS):
        report[endpoint] = _endpoint(e, counts[e], hits[e], controls, blocks[:, e], conditional[e], width)
    report['competitive_at'] = [ep for ep in ENDPOINTS if report[ep]['competitive']]
    return report
