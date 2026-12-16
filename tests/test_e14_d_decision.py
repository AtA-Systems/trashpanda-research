"""Synthetic identities, paths and world masks; no terminal examples."""
import json
import pytest

from scripts import e14_d_decision as d
from test_e14_decision import cell, panel, FULL
from test_e14_lock import fixture


def scores():
    record = d.lock.seal(*fixture(), True)
    def envelope(key, result, scope):
        return dict(key=key, scope=scope, result=result, panel='a'*64, seal=d.lock.digest(record))
    main = {k: envelope(k, row, 'main') for k, row in panel().items()}
    swaps = {}
    for key in dict.fromkeys(t['parent_key'] for t in d.lock.refits()):
        hashes = dict.fromkeys(['core','anchor','prefix_core','prefix_anchor','original'], 'a'*64)
        hashes['original-tokenizer'] = d.e14_mod._reference_vocab().identity
        names = {'original'}
        for role, lang in d.e14_swap._ROLES:
            for version in ('incumbent', 'fresh'):
                name = version+'-'+lang
                names.add(name)
                hashes[role+'-'+name] = d.lock.digest([key, name, role])
                hashes[role+'-'+name+'-tokenizer'] = d.d13_data.tokenizer(lang).identity
        cal = {n: dict(correct=16, form=16, exhausted=0, bits='ffff', form_bits='ffff',
                       exhausted_bits='0000') for n in names}
        routes = d.e14_swap._routes()
        cells = {task: {name: cell() for name in routes} for task in d.pc.TASKS}
        swaps[key] = envelope(key, dict(partner_hashes=hashes, routes=routes, calibration=cal,
                                         cells=cells), 'replacement')
    return record, main, swaps


def test_matched_breaks_and_fixes():
    record, main, swaps = scores()
    key = next(iter(swaps))
    main[key]['result']['cells']['early']['en-es'] = cell(FULL ^ 1)
    path = 'encoder-en-es'
    cells = swaps[key]['result']['cells']['early']
    cells[path] = cell(FULL ^ 2)
    report = d.analyze(record, main, swaps)
    assert report['decision'] == 'pass'
    json.dumps(report, allow_nan=False)
    tr = report['systems'][key]['early'][path]['transition']
    assert tr == dict(retained=254, broken=1, fixed=1, still_wrong=0,
                      broken_pct=100/256, conditional_pct=100/255)
    assert d._transition(0, FULL)['conditional_pct'] is None
    cells[path] = cell(FULL >> 13)
    assert d.analyze(record, main, swaps)['swap_failures'] == [[key,'early',path,'individual broken']]
    for row in swaps.values():
        row['result']['cells']['early'][path] = cell(FULL >> 6)
    assert d.analyze(record, main, swaps)['swap_failures'] == [['early',path,'mean broken']]


def test_calibration_and_weak_incumbent():
    record, main, swaps = scores()
    row = next(iter(swaps.values()))['result']
    row['calibration']['fresh-es'].update(correct=15,bits='fffe')
    assert d.analyze(record, main, swaps)['decision'] == 'fail'
    row['cells']['one']['structured-original'] = cell(0)
    assert d.analyze(record, main, swaps)['decision'] == 'inconclusive'


@pytest.mark.parametrize('bad', ['routing','mask','missing','panel','partner','calibration'])
def test_reject_drift(bad):
    record, main, swaps = scores()
    row = next(iter(swaps.values()))
    result = row['result']
    if bad == 'routing': result['routes']['decoder-es-en']['encoder'] = 'fresh-es'
    if bad == 'mask': result['cells']['one']['fresh-es-original']['paired'] = 1
    if bad == 'missing': main.popitem()
    if bad == 'panel': row['panel'] = 'b'*64
    if bad == 'partner': result['partner_hashes']['prefix_anchor'] = 'b'*64
    if bad == 'calibration': result['calibration']['fresh-es']['correct'] = 0
    with pytest.raises(ValueError):
        d.analyze(record, main, swaps)


def test_mean_form_loss_and_cross_language_are_separate():
    record, main, swaps = scores()
    for key, row in swaps.items():
        cells = row['result']['cells']['late']
        cells['decoder-es-en'] = cell(form=FULL >> 3)
        cells['encoder-es-es'] = cell(FULL >> 13)
        main[key]['result']['cells']['late']['es-en'] = cell(FULL >> 6)
    report = d.analyze(record, main, swaps)
    assert report['incumbent_failures'] == [['late', 'es-en', 'cross-language']]
    assert ['late', 'decoder-es-en', 'form'] in report['swap_failures']
    assert ['late', 'encoder-es-es', 'structured loss'] in report['swap_failures']
    assert report['decision'] == 'inconclusive'
