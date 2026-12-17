"""Synthetic 14F v2 decision evidence only; no scorer, panel or fits."""
import json

import pytest

from scripts import e14_swap
from scripts.e14f_decision import reduce


PARENTS = [f'14F-{i}-S' for i in range(17000, 17005)]
P = PARENTS[0]
FULL = (1 << 256) - 1
ARITY = {'one': 2, 'early': 4, 'late': 4, 'variables': 4}


def bits(n):
    return f'{n:064x}'


def cell(task, a=FULL, b=FULL, relevant=FULL, irrelevant=FULL, form=FULL, exhausted=0):
    n = ARITY[task]
    masks = dict(correct=list(map(bits, [a, b, relevant, irrelevant][:n])),
                 form=[bits(form)] + [bits(FULL)]*(n-1),
                 exhausted=[bits(exhausted)] + [bits(0)]*(n-1), paired=bits(a & b))
    if n == 4:
        masks['all_four'] = bits(a & b & relevant & irrelevant)
    return masks


def result(routes, names):
    return dict(routes=routes, partner_hashes={}, after_hashes={},
                calibration={k: dict(correct=16, form=16, exhausted=0, bits='ffff',
                                     form_bits='ffff', exhausted_bits='0000') for k in names},
                cells={t: {path: cell(t) for path in routes} for t in ARITY})


@pytest.fixture
def evidence():
    scores, certified = {}, {}
    for i, parent in enumerate(PARENTS):
        routes = {f'{src}-{dst}': dict(encoder='incumbent-'+src, decoder='incumbent-'+dst)
                  for src in ('en', 'es') for dst in ('en', 'es')}
        scores[parent] = dict(main=result(routes, ['incumbent-en', 'incumbent-es']),
                              replacement=result(e14_swap._routes(), ['fresh-en', 'fresh-es', 'original']))
        for j in (0, 1):
            certified[f'14F-refit-{17100 + 4*i + j}'] = True
    return scores, certified


def find(rows, task, path, parent=None):
    matches = [r for r in rows if (r['task'], r['path'], r.get('parent')) == (task, path, parent)]
    assert len(matches) == 1
    return matches[0]


def gates(report):
    return [(v['gate'], v['actual']) for v in report['violations']]


def test_inventory_mixed_arities_and_diagnostic_controls(evidence):
    scores, _ = evidence
    extra = scores[P]['replacement']
    extra['calibration']['original'].update(correct=0, bits='0000', form=0, form_bits='0000',
                                            exhausted=16, exhausted_bits='ffff')
    extra['calibration']['fresh-es'].update(form=0, form_bits='0000')
    extra['cells']['one']['structured-fresh-en'] = cell('one', a=0, form=0, exhausted=FULL)
    extra['cells']['late']['encoder-es-en'] = cell('late', relevant=1, irrelevant=2)
    report = reduce(*evidence)
    assert report['verdict'] == 'pass' and not report['violations']
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert len(report['swap_cells']) == 32 and len(report['parent_cells']) == 160
    assert len(report['paths']) == 52 and len(report['parent_paths']) == 260
    detail = report['parent_paths'] + report['parent_cells']
    assert len({(r['parent'], r['task'], r['path']) for r in detail}) == 420
    assert sum(r['outputs'] for r in detail) == 376320
    one = find(report['parent_paths'], 'one', 'structured-fresh-en', P)
    assert one['exhausted'] == 256 and one['form'] == 256 and one['paired'] == 0
    assert not {'all_four', 'relevant', 'irrelevant'} & one.keys()
    assert 'all_four' not in one['masks'] and len(one['masks']['correct']) == 2
    late = find(report['parent_cells'], 'late', 'encoder-es-en', P)
    assert late['all_four'] == 0 and late['relevant'] == late['irrelevant'] == 1
    assert late['masks']['correct'][2:] == [bits(1), bits(2)]
    assert late['job'] == '14F-refit-17101'
    assert find(report['parent_cells'], 'late', 'decoder-es-en', P)['job'] == '14F-refit-17102'
    assert report['calibration'][P]['original']['exhausted'] == 16


def test_transitions_no_netting_and_sensitivity(evidence):
    scores, _ = evidence
    path = 'decoder-en-es'
    scores[P]['main']['cells']['one']['en-es'] = cell('one', a=FULL ^ 1, b=FULL ^ 2)
    scores[P]['replacement']['cells']['one'][path] = cell('one', a=FULL ^ 4, b=FULL ^ 2)
    report = reduce(*evidence)
    assert report['verdict'] == 'pass'
    row = find(report['parent_cells'], 'one', path, P)
    assert [row[k] for k in ('retained', 'broken', 'fixed', 'still_wrong')] == [253, 1, 1, 1]
    assert row['conditional_break_rate'] == 1/254 and row['break_rate'] == 1/256
    totals = find(report['swap_cells'], 'one', path)
    assert totals['broken'] == totals['fixed'] == totals['still_wrong'] == 1
    assert totals['conditional_break_rate'] == 1/1278
    assert totals['parent_range']['broken'] == [0, 1]
    loo = totals['leave_one_out']
    assert loo[P]['broken'] == 0 and loo[P]['worlds'] == 1024
    assert loo[PARENTS[-1]]['conditional_break_rate'] == 1/1022
    for scopes in scores.values():
        scopes['main']['cells']['one']['en-es'] = cell('one', b=0)
    report = reduce(*evidence)
    assert report['verdict'] == 'inconclusive'
    assert find(report['swap_cells'], 'one', path)['conditional_break_rate'] is None
    assert find(report['parent_cells'], 'one', path, P)['conditional_break_rate'] is None


@pytest.mark.parametrize('scope,path,verdict', [('main', 'es-es', 'inconclusive'),
                                               ('replacement', 'encoder-es-es', 'fail')])
@pytest.mark.parametrize('task,minimum', [('one', 2535), ('variables', 5069)])
def test_exact_form_threshold(evidence, scope, path, verdict, task, minimum):
    cells = evidence[0][P][scope]['cells'][task]
    missing = 1280*ARITY[task] - minimum
    cells[path] = cell(task, form=FULL >> missing)
    assert reduce(*evidence)['verdict'] == 'pass'
    cells[path] = cell(task, form=FULL >> (missing+1))
    report = reduce(*evidence)
    assert report['verdict'] == verdict and gates(report) == [('form', minimum-1)]


def test_exact_structured_and_cross_language(evidence):
    scopes = evidence[0][P]
    control = scopes['replacement']['cells']['early']
    main = scopes['main']['cells']['variables']
    control['structured-original'] = cell('early', b=FULL >> 38)
    main['es-en'] = cell('variables', a=FULL >> 25)
    assert reduce(*evidence)['verdict'] == 'pass'
    control['structured-original'] = cell('early', b=FULL >> 39)
    main['es-en'] = cell('variables', a=FULL >> 26)
    report = reduce(*evidence)
    assert report['verdict'] == 'inconclusive'
    assert gates(report) == [('structured', 1241), ('cross_drop', 26)]


@pytest.mark.parametrize('swap', [False, True])
def test_exact_structured_drop(evidence, swap):
    scopes = evidence[0][P]
    main = scopes['main']['cells']['one']
    extra = scopes['replacement']['cells']['one']
    # A weak single parent isn't a veto. Share incumbent errors to isolate
    # the swap drop from both break gates.
    main['en-en'] = cell('one', b=FULL >> 64)
    extra['decoder-en-en'] = cell('one', b=FULL >> 64)
    assert reduce(*evidence)['verdict'] == 'pass'
    if swap:
        extra['decoder-en-en'] = cell('one', b=FULL >> 65)
    else:
        main['en-en'] = cell('one', b=FULL >> 65)
    report = reduce(*evidence)
    assert report['verdict'] == ('fail' if swap else 'inconclusive')
    assert gates(report) == [('structured_drop', 65)]


@pytest.mark.parametrize('path', ['encoder-en-es', 'decoder-es-en'])
def test_exact_break_limits_and_all_attempts(evidence, path):
    scores, _ = evidence
    for p, breaks in zip(PARENTS, (12, 10, 3, 0, 0)):
        scores[p]['replacement']['cells']['late'][path] = cell('late', a=FULL >> breaks)
    assert reduce(*evidence)['verdict'] == 'pass'
    scores[PARENTS[-1]]['replacement']['cells']['late'][path] = cell('late', a=FULL >> 1)
    report = reduce(*evidence)
    assert report['verdict'] == 'fail' and gates(report) == [('mean_broken', 26)]
    for p in PARENTS[1:]:
        scores[p]['replacement']['cells']['late'][path] = cell('late')
    scores[P]['replacement']['cells']['late'][path] = cell('late', a=FULL >> 13)
    report = reduce(*evidence)
    assert report['verdict'] == 'fail' and gates(report) == [('individual_broken', 13)]
    assert report['certified_failures'] == (['14F-refit-17100'] if path.startswith('encoder') else [])


def test_rejection_even_with_perfect_swaps_and_empty_subset(evidence):
    scores, cert = evidence
    cert['14F-refit-17101'] = False
    report = reduce(*evidence)
    assert report['verdict'] == 'fail' and gates(report) == [('certificate', False)]
    assert report['certified_count'] == 9
    assert report['rejected_would_integrate'] == ['14F-refit-17101']
    assert find(report['certified_only'], 'one', 'encoder-es-en')['parents'] == PARENTS[1:]
    assert find(report['certified_only'], 'one', 'encoder-en-es')['worlds'] == 1280
    scores[P]['replacement']['cells']['one']['encoder-es-en'] = cell('one', b=FULL >> 13)
    cert.update(dict.fromkeys(cert, False))
    report = reduce(*evidence)
    assert len(report['rejected_would_integrate']) == 9 and len(report['violations']) == 11
    assert find(report['swap_cells'], 'one', 'encoder-es-en')['broken'] == 13
    assert len(report['certified_only']) == 16
    for row in report['certified_only']:
        assert row['worlds'] == row['outputs'] == 0 and not row['parents']
        assert row['break_rate'] is row['conditional_break_rate'] is None


def test_prerequisite_precedence_without_short_circuit(evidence):
    scores, cert = evidence
    main, extra = scores[P]['main'], scores[P]['replacement']
    extra['calibration']['fresh-en'].update(bits='fffe', correct=15)
    assert reduce(*evidence)['verdict'] == 'fail'
    main['calibration']['incumbent-es'].update(bits='fffd', correct=15)
    assert reduce(*evidence)['verdict'] == 'inconclusive'
    cert['14F-refit-17100'] = False
    extra['cells']['one']['decoder-es-en'] = cell('one', a=0, form=0, exhausted=FULL)
    report = reduce(*evidence)
    assert report['verdict'] == 'inconclusive'
    assert gates(report) == [('calibration', 15), ('calibration', 15), ('certificate', False),
                             ('individual_broken', 256), ('structured_drop', 256),
                             ('form', 2304), ('mean_broken', 256)]
    scores[PARENTS[-1]]['replacement']['cells']['variables']['fresh-es-original']['paired'] = 0
    with pytest.raises(ValueError):
        reduce(*evidence)


@pytest.mark.parametrize('bad', [
    'parent', 'scope', 'decoder-certificate', 'nonbool', 'extra-field', 'missing-result',
    'main-route', 'swap-route', 'control-route', 'task', 'path', 'control', 'hash-drift',
    'wrong-calibration-scope', 'missing-calibration', 'cal-extra', 'cal-bool', 'cal-count',
    'cal-uppercase', 'cal-overlap-form', 'cal-overlap-correct', 'cal-width', 'cal-float',
    'pair-arity', 'quartet-arity', 'tuple', 'one-all-four', 'no-all-four', 'all-four',
    'paired', 'uppercase', 'width', 'newline', 'integer', 'exhausted-correct', 'exhausted-form',
])
def test_reject_malformed_evidence(evidence, bad):
    scores, cert = evidence
    main, extra = scores[P]['main'], scores[P]['replacement']
    one = main['cells']['one']['en-es']
    quartet = extra['cells']['variables']['structured-original']
    cal = extra['calibration']['original']
    if bad == 'parent': scores['14F-17005-S'] = scores.pop(P)
    if bad == 'scope': scores[P].pop('main')
    if bad == 'decoder-certificate': cert['14F-refit-17102'] = cert.pop('14F-refit-17100')
    if bad == 'nonbool': cert['14F-refit-17101'] = 1
    if bad == 'extra-field': one['a'] = bits(FULL)
    if bad == 'missing-result': extra.pop('after_hashes')
    if bad == 'main-route': main['routes']['en-es']['decoder'] = 'incumbent-en'
    if bad == 'swap-route': extra['routes']['decoder-es-en']['encoder'] = 'fresh-es'
    if bad == 'control-route': extra['routes']['fresh-es-original']['encoder'] = 'fresh-en'
    if bad == 'task': main['cells'].pop('late')
    if bad == 'path': main['cells']['early']['extra'] = quartet
    if bad == 'control': extra['cells']['one'].pop('structured-fresh-es')
    if bad == 'hash-drift': extra['after_hashes']['anchor'] = '1'*64
    if bad == 'wrong-calibration-scope': main['calibration']['original'] = extra['calibration'].pop('original')
    if bad == 'missing-calibration': extra['calibration'].pop('fresh-es')
    if bad == 'cal-extra': cal['paired'] = 16
    if bad == 'cal-bool': cal['exhausted'] = False
    if bad == 'cal-count': cal['form'] = 15
    if bad == 'cal-uppercase': cal['bits'] = 'FFFF'
    if bad == 'cal-overlap-form': cal.update(bits='fffe', correct=15, exhausted_bits='0001', exhausted=1)
    if bad == 'cal-overlap-correct': cal.update(form_bits='fffe', form=15, exhausted_bits='0001', exhausted=1)
    if bad == 'cal-width': cal['exhausted_bits'] = '00000'
    if bad == 'cal-float': cal['correct'] = 16.0
    if bad == 'pair-arity': one['form'] *= 2
    if bad == 'quartet-arity': quartet['correct'] = quartet['correct'][:2]
    if bad == 'tuple': one['exhausted'] = tuple(one['exhausted'])
    if bad == 'one-all-four': one['all_four'] = bits(FULL)
    if bad == 'no-all-four': quartet.pop('all_four')
    if bad == 'all-four': quartet['correct'][3] = bits(FULL ^ 1)
    if bad == 'paired': one['correct'][1] = bits(FULL ^ 1)
    if bad == 'uppercase': one['form'][0] = 'F'*64
    if bad == 'width': one['exhausted'][1] = '0'*63
    if bad == 'newline': quartet['form'][2] = '0'*63 + '\n'
    if bad == 'integer': quartet['exhausted'][2] = 0
    if bad == 'exhausted-correct': one.update(cell('one', form=0, exhausted=1))
    if bad == 'exhausted-form': one.update(cell('one', a=0, exhausted=1))
    with pytest.raises(ValueError):
        reduce(*evidence)
