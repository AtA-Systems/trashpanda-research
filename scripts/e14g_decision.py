"""Offline G2 reduction. Caller authenticates G1 and binds audit hashes to artifacts."""
import math
import re

from scripts import e14g_design as design


WIDTH = dict(one=2, early=6, late=6, variables=3)
DESTINATIONS = ('en', 'es')
HASHES = ('parent_sha', 'source_sha', 'component_sha', 'anchor_sha')


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _keys(obj, keys):
    _require(type(obj) is dict and obj.keys() == set(keys), f'Expected fields {keys}')


def _exact(a, b):
    # Python equality alone accepts e.g. 1 in place of True.
    if type(a) is not type(b):
        return False
    if type(a) is dict:
        return a.keys() == b.keys() and all(_exact(a[k], b[k]) for k in a)
    if type(a) is list:
        return len(a) == len(b) and all(_exact(x, y) for x, y in zip(a, b))
    return a == b


def _count(n, limit):
    _require(type(n) is int and 0 <= n <= limit, 'Invalid count')
    return n


def _local(record, rows):
    _keys(record, ('groups', 'loss', 'max_slot_mse', 'wrong_validity', 'certified'))
    groups = record['groups']
    _keys(groups, WIDTH)
    losses, peak, wrong = [], 0., 0
    for task, width in WIDTH.items():
        g = groups[task]
        _keys(g, ('valid', 'loss', 'mse', 'wrong_validity'))
        valid = ([rows]*width + [0]*(16-width))*2
        _require(_exact(g['valid'], valid), 'Invalid slot denominators')
        mse = g['mse']
        _require(type(mse) is list and len(mse) == 32, 'Missing slot errors')
        for x in [g['loss'], *mse]:
            _require(type(x) is float and math.isfinite(x) and x >= 0, 'Invalid local measurement')
        _require(all(n or not x for n, x in zip(valid, mse)), 'Error on absent slot')
        peak = max(peak, max(mse))
        wrong += _count(g['wrong_validity'], rows*32)
        losses.append(g['loss'])
    loss = sum(losses)/4
    _require(math.isfinite(loss), 'Nonfinite mean loss')
    expected = dict(groups=groups, loss=loss, max_slot_mse=peak, wrong_validity=wrong,
                    certified=loss < .001 and peak < .005 and wrong == 0)
    _require(_exact(record, expected), 'Incorrect local certificate')
    return expected


def _bits(values, size):
    _require(type(values) is list and len(values) == size and all(
        type(v) is str and re.fullmatch('[0-9a-f]{24}', v) for v in values), 'Invalid V masks')
    return [int(v, 16) for v in values]


def _cell(c, edits):
    fields = ['bits', 'paired', 'form', 'exhausted', 'form_bits', 'exhausted_bits']
    _keys(c, fields + (['all_four'] if edits else []))
    hits = _bits(c['bits'], 4 if edits else 2)
    paired = hits[0] & hits[1]
    _require(c['paired'] == f'{paired:024x}', 'Incorrect paired mask')
    if edits:
        _require(c['all_four'] == f'{paired & hits[2] & hits[3]:024x}', 'Incorrect edit mask')
    form = _bits(c['form_bits'], 2)
    exhausted = _bits(c['exhausted_bits'], 2)
    for i in (0, 1):
        _require(not exhausted[i] & (form[i] | hits[i]), 'Exhausted answer counted')
    for name, masks in [('form', form), ('exhausted', exhausted)]:
        _require(_count(c[name], 192) == sum(m.bit_count() for m in masks), 'Incorrect '+name)
    return paired


def _run(job, audit, terminal, incumbents):
    _keys(audit, ('S', 'V', 'cells', 'isolated', *HASHES))
    for key in HASHES:
        _require(type(audit[key]) is str and re.fullmatch('[0-9a-f]{64}', audit[key]), key)
    isolated = None if job['arm'] == 'continue-all' else True
    _require(audit['isolated'] is isolated, 'Invalid isolation')
    screen, validation = _local(audit['S'], 64), _local(audit['V'], 192)
    _require(_exact(terminal, screen), 'Terminal S mismatch')
    _keys(audit['cells'], WIDTH)
    cells = {}
    integration = True
    for task in WIDTH:
        routes = audit['cells'][task]
        _keys(routes, DESTINATIONS)
        cells[task] = {}
        for dst, pair in routes.items():
            _keys(pair, ('incumbent', 'refit'))
            old, new = (_cell(pair[k], task != 'one') for k in ('incumbent', 'refit'))
            identity = job['input'], task, dst
            baseline = incumbents.setdefault(identity, pair['incumbent'])
            _require(baseline == pair['incumbent'], 'Incumbent changed across arms')
            broken = (old & ~new).bit_count()
            ok = broken <= 4 and pair['refit']['form'] >= 191
            cells[task][dst] = dict(**pair, broken=broken, fixed=(new & ~old).bit_count(),
                                    retained=(old & new).bit_count(), still_wrong=96-(old | new).bit_count(),
                                    passed=ok)
            integration &= ok
    return dict(job=job, S=screen, V=validation, cells=cells, integration=integration,
                passed=screen['certified'] and validation['certified'] and integration,
                isolated=isolated, **{k: audit[k] for k in HASHES})


def _originals(originals, plan):
    _keys(originals, [s['key'] for s in plan['sources']])
    targets = {key: slot for _, key, _, slot in plan['cases']}
    passes, unchanged = {}, {}
    for key, record in originals.items():
        _require(type(record) is dict and {'action', 'slot', 'audit', 'detail', 'max_broken',
                 'min_form', 'integration'} <= record.keys(), 'Incomplete G1 summary')
        action = 'repair' if key in targets else 'keep'
        _require(record['action'] == action and _exact(record['slot'], targets.get(key)), 'G1 routing')
        _require(record['audit'] in ('keep', 'repair', 'reject'), 'Invalid G1 V action')
        _keys(record['detail'], WIDTH)
        breaks = []
        for routes in record['detail'].values():
            _keys(routes, DESTINATIONS)
            for cell in routes.values():
                _require(type(cell) is dict, 'Invalid G1 cell')
                breaks.append(_count(cell.get('broken'), 96))
        _require(_count(record['max_broken'], 96) == max(breaks), 'G1 broken mismatch')
        min_form = _count(record['min_form'], 192)
        integration = max(breaks) <= 4 and min_form >= 191
        _require(record['integration'] is integration, 'G1 integration mismatch')
        passes[key] = action == 'keep' and record['audit'] == 'keep' and integration
        if key not in targets:
            unchanged[key] = passes[key]
    _require(len(unchanged) == 17, 'Incomplete unchanged roster')
    return passes, unchanged


def reduce(originals, results):
    """Reject invalid evidence; retain finite misses, including forced stress controls."""
    plan = design.plan()
    original_passes, unchanged = _originals(originals, plan)
    _require(type(results) is list and len(results) == len(plan['jobs']) == 18, 'Incomplete G2')
    incumbents, runs = {}, []
    arm_passes = dict.fromkeys(design.ARMS, 0)
    for job, result in zip(plan['jobs'], results):
        _keys(result, ('job', 'audit', 'terminal'))
        _require(_exact(result['job'], job), 'Unexpected G2 job or order')
        run = _run(job, result['audit'], result['terminal'], incumbents)
        runs.append(run)
        arm_passes[job['arm']] += run['passed']
    qualified = {arm: n == 6 for arm, n in arm_passes.items()}
    nomination = None
    if all(unchanged.values()):
        nomination = next((a for a in ('continue-row', 'reset-row') if qualified[a]), None)
    updates = sum(run['job']['updates'] for run in runs)
    counts = dict(originals=len(originals), repaired=len(runs), original_passes=sum(original_passes.values()),
                  repaired_passes=sum(arm_passes.values()), unchanged_passes=sum(unchanged.values()),
                  audited_cells=8*(len(originals)+len(runs)), updates=updates, presentations=64*updates)
    return dict(results=runs, original_passes=original_passes, unchanged=unchanged, counts=counts,
                arm_passes=arm_passes, qualified=qualified, nomination=nomination)
