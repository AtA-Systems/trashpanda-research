"""14F v2 offline decision sheet. No model, panel or scoring-code dependency.

The caller verifies claims, seal, hash identities and certificate measurements.
Here we independently reconstruct the planned jobs/routes, validate the complete
mask inventory, and apply the gates only to all-attempt integer counts.
"""
from copy import deepcopy
import re


LANGS = ('en', 'es')
PARENTS = tuple(f'14F-{seed}-S' for seed in range(17000, 17005))
REFITS = {(parent, role, lang): f'14F-refit-{17100 + 4*i + j}'
          for i, parent in enumerate(PARENTS)
          for j, (role, lang) in enumerate((('encoder', 'en'), ('encoder', 'es'),
                                           ('decoder', 'en'), ('decoder', 'es')))}
ARITY = {'one': 2, 'early': 4, 'late': 4, 'variables': 4}
QUESTIONS = ('a', 'b', 'relevant', 'irrelevant')
CHANNELS = ('correct', 'form', 'exhausted')
CALIBRATION = {'main': ('incumbent-en', 'incumbent-es'),
               'replacement': ('fresh-en', 'fresh-es', 'original')}
BASE = 'structured-original'
MAIN = {f'{src}-{dst}': dict(encoder=f'incumbent-{src}', decoder=f'incumbent-{dst}')
        for src in LANGS for dst in LANGS}
SWAPS = {f'{role}-{direction}': route | {role: route[role].replace('incumbent', 'fresh')}
         for role in ('encoder', 'decoder') for direction, route in MAIN.items()}
CONTROLS = {BASE: dict(encoder='structured', decoder='original')}
for name in (*CALIBRATION['main'], 'fresh-en', 'fresh-es'):
    CONTROLS[f'structured-{name}'] = dict(encoder='structured', decoder=name)
    CONTROLS[f'{name}-original'] = dict(encoder=name, decoder='original')
ROUTES = {'main': MAIN, 'replacement': SWAPS | CONTROLS}


def _keys(obj, expected, where):
    if type(obj) is not dict or obj.keys() != set(expected):
        raise ValueError(f'{where}: wrong key set')


def _mask(value, width, where):
    if type(value) is not str or len(value) != width or not re.fullmatch('[0-9a-f]+', value):
        raise ValueError(f'{where}: expected {width} lowercase hex digits')
    return int(value, 16)


def _calibration(row, where):
    fields = ('bits', 'form_bits', 'exhausted_bits')
    _keys(row, (*CHANNELS, *fields), where)
    correct, form, exhausted = masks = [_mask(row[k], 4, where) for k in fields]
    for channel, mask in zip(CHANNELS, masks):
        if type(row[channel]) is not int or row[channel] != mask.bit_count():
            raise ValueError(f'{where}: inconsistent calibration {channel}')
    if exhausted & (correct | form):
        raise ValueError(f'{where}: exhausted calibration success')


def _cell(cell, arity, where):
    fields = {*CHANNELS, 'paired'}
    if arity == 4:
        fields.add('all_four')
    _keys(cell, fields, where)
    masks = {}
    for key in CHANNELS:
        values = cell[key]
        if type(values) is not list or len(values) != arity:
            raise ValueError(f'{where}: wrong {key} arity')
        masks[key] = [_mask(v, 64, where) for v in values]
    for correct, form, exhausted in zip(*(masks[k] for k in CHANNELS)):
        if exhausted & (correct | form):
            raise ValueError(f'{where}: exhausted success')
    answers = masks['correct']
    paired = answers[0] & answers[1]
    if _mask(cell['paired'], 64, where) != paired:
        raise ValueError(f'{where}: inconsistent paired mask')
    counts = dict(worlds=256, outputs=256*arity, paired=paired.bit_count(),
                  form=sum(map(int.bit_count, masks['form'])),
                  exhausted=sum(map(int.bit_count, masks['exhausted'])))
    counts.update({q: bits.bit_count() for q, bits in zip(QUESTIONS[:arity], answers)})
    if arity == 4:
        all_four = paired & answers[2] & answers[3]
        if _mask(cell['all_four'], 64, where) != all_four:
            raise ValueError(f'{where}: inconsistent all-four mask')
        counts['all_four'] = all_four.bit_count()
    return counts


def _validate(scores, certified):
    _keys(scores, PARENTS, 'parents')
    _keys(certified, [REFITS[p, 'encoder', lang] for p in PARENTS for lang in LANGS], 'certificates')
    if any(type(v) is not bool for v in certified.values()):
        raise ValueError('Expected Boolean certificate decisions')
    counts = {}
    for parent in PARENTS:
        _keys(scores[parent], ROUTES, parent)
        for scope, routes in ROUTES.items():
            result = scores[parent][scope]
            where = f'{parent}/{scope}'
            _keys(result, ('cells', 'routes', 'calibration', 'partner_hashes', 'after_hashes'), where)
            if result['routes'] != routes:
                raise ValueError(f'{where}: unexpected routing')
            if (type(result['partner_hashes']) is not dict or type(result['after_hashes']) is not dict
                    or result['partner_hashes'] != result['after_hashes']):
                raise ValueError(f'{where}: changed partner map')
            _keys(result['calibration'], CALIBRATION[scope], where + '/calibration')
            for name, row in result['calibration'].items():
                _calibration(row, f'{where}/{name}')
            _keys(result['cells'], ARITY, where + '/tasks')
            for task, arity in ARITY.items():
                cells = result['cells'][task]
                _keys(cells, routes, f'{where}/{task}')
                for path in routes:
                    counts[parent, task, path] = _cell(cells[path], arity, f'{where}/{task}/{path}')
    return counts


def _transition(before, after):
    i, r = int(before['paired'], 16), int(after['paired'], 16)
    return dict(incumbent_paired=i.bit_count(), retained=(i & r).bit_count(),
                broken=(i & ~r).bit_count(), fixed=(r & ~i).bit_count(),
                still_wrong=256 - (i | r).bit_count())


def _rates(counts):
    """Descriptive fractions only; condition on the actual incumbent successes."""
    if 'broken' not in counts:
        return counts
    broken, worlds, successes = counts['broken'], counts['worlds'], counts['incumbent_paired']
    return dict(counts, break_rate=broken/worlds if worlds else None,
                conditional_break_rate=broken/successes if successes else None)


def _summary(rows, *, subset=None):
    """Sum additive counts, including zero exposure for an empty certified subset."""
    parents = PARENTS if subset is None else subset
    fields = rows[PARENTS[0]].keys()
    columns = {k: [rows[p][k] for p in parents] for k in fields}
    totals = {k: sum(values) for k, values in columns.items()}
    result = dict(parents=list(parents), **_rates(totals))
    if subset is None:
        result['parent_range'] = {k: [min(v), max(v)] for k, v in columns.items()}
        result['leave_one_out'] = {p: _rates({k: totals[k] - row[k] for k in fields})
                                   for p, row in rows.items()}
    return result


def _performance(task, path, totals, violations):
    swap = path in SWAPS
    cell = dict(stage='replacement' if swap else 'prerequisite', task=task, path=path)
    if path == BASE and totals['paired'] < 1242:
        violations.append(dict(cell, gate='structured', actual=totals['paired'], minimum=1242))
    if path in CONTROLS:
        return
    if totals['structured_drop'] > 64:
        violations.append(dict(cell, gate='structured_drop', actual=totals['structured_drop'], maximum=64))
    minimum = 2535 if task == 'one' else 5069
    if totals['form'] < minimum:
        violations.append(dict(cell, gate='form', actual=totals['form'], minimum=minimum))
    if totals.get('cross_drop', 0) > 25:
        violations.append(dict(cell, gate='cross_drop', actual=totals['cross_drop'], maximum=25))
    if swap and totals['broken'] > 25:
        violations.append(dict(cell, gate='mean_broken', actual=totals['broken'], maximum=25))


def _components(scores, certified, violations):
    calibration, attempts = {}, {}
    for p in PARENTS:
        calibration[p] = {}
        for scope, names in CALIBRATION.items():
            for name in names:
                cal = scores[p][scope]['calibration'][name]
                calibration[p][name] = cal.copy()
                if name != 'original' and cal['correct'] != 16:
                    stage = 'prerequisite' if scope == 'main' else 'replacement'
                    violations.append(dict(stage=stage, gate='calibration', parent=p, decoder=name,
                                           actual=cal['correct'], minimum=16))
        for lang in LANGS:
            job = REFITS[p, 'encoder', lang]
            attempts[job] = dict(parent=p, language=lang, certified=certified[job], max_broken=0)
            if not certified[job]:
                violations.append(dict(stage='replacement', gate='certificate', parent=p, job=job,
                                       actual=False, required=True))

    return calibration, attempts


def reduce(scores, certified):
    """Return the v2 decision, or raise ValueError for malformed evidence.

    swap_cells/parent_cells cover the 32/160 swaps. paths/parent_paths cover
    the other 13 routes per task. Parent masks are in A/B[/relevant/irrelevant]
    order. Integration by encoder uses the only *individual* integration gate
    (at most 12 breaks in each of eight cells), never a new per-fit mean gate.
    """
    counts = _validate(scores, certified)
    violations = []
    calibration, attempts = _components(scores, certified, violations)
    paths, parent_paths, swap_cells, parent_cells, certified_only = [], [], [], [], []
    for task in ARITY:
        for path in (*MAIN, *CONTROLS, *SWAPS):
            scope = 'main' if path in MAIN else 'replacement'
            swap = path in SWAPS
            cell = dict(task=task, path=path)
            rows, accepted = {}, []
            for p in PARENTS:
                masks = scores[p][scope]['cells'][task][path]
                row = rows[p] = counts[p, task, path]
                detail = dict(cell, parent=p, masks=deepcopy(masks))
                if path in MAIN or swap:
                    row['structured_drop'] = counts[p, task, BASE]['paired'] - row['paired']
                if path in MAIN:
                    src, dst = path.split('-')
                    if src != dst:
                        row['cross_drop'] = counts[p, task, f'{src}-{src}']['paired'] - row['paired']
                if swap:
                    role, src, dst = path.split('-')
                    job = REFITS[p, role, src if role == 'encoder' else dst]
                    detail['job'] = job
                    before = scores[p]['main']['cells'][task][f'{src}-{dst}']
                    row.update(_transition(before, masks))
                    if row['broken'] > 12:
                        violations.append(dict(cell, stage='replacement', gate='individual_broken',
                                               parent=p, job=job, actual=row['broken'], maximum=12))
                    if role == 'encoder':
                        attempt = attempts[job]
                        attempt['max_broken'] = max(attempt['max_broken'], row['broken'])
                        detail['certified'] = certified[job]
                        if certified[job]:
                            accepted.append(p)
                (parent_cells if swap else parent_paths).append(dict(detail, **_rates(row)))
            totals = _summary(rows)
            (swap_cells if swap else paths).append(dict(cell, **totals))
            _performance(task, path, totals, violations)
            if path.startswith('encoder-'):
                certified_only.append(dict(cell, **_summary(rows, subset=accepted)))

    for attempt in attempts.values():
        attempt['integrated'] = attempt['max_broken'] <= 12
    verdict = 'fail' if violations else 'pass'
    if any(v['stage'] == 'prerequisite' for v in violations):
        verdict = 'inconclusive'
    return dict(verdict=verdict, violations=violations, swap_cells=swap_cells, parent_cells=parent_cells,
                paths=paths, parent_paths=parent_paths, calibration=calibration, encoder_attempts=attempts,
                certified_count=sum(certified.values()), certified_only=certified_only,
                rejected_would_integrate=[j for j, a in attempts.items() if not a['certified'] and a['integrated']],
                certified_failures=[j for j, a in attempts.items() if a['certified'] and not a['integrated']])
