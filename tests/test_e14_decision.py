"""Synthetic terminal masks only; no examples, checkpoints or model imports."""
import json

import numpy as np
import pytest

from scripts import e14_decision as decision

FULL = (1 << 256) - 1


def cell(paired=FULL, edited=FULL, form=FULL):
    bits = dict(a=FULL, b=paired, relevant=edited, irrelevant=FULL,
                paired=paired, all_four=paired & edited)
    return dict({k: v.bit_count() for k, v in bits.items()}, a_relevant=edited.bit_count(),
                a_irrelevant=256, form=4 * form.bit_count(), exhausted=0,
                bits={k: f'{v:064x}' for k, v in bits.items()},
                form_bits=dict.fromkeys(decision.QUESTIONS, f'{form:064x}'),
                exhausted_bits=dict.fromkeys(decision.QUESTIONS, '0'*64))


def panel():
    return {j['key']: dict(cells={t: {d: cell() for d in decision.ROUTES} for t in decision.TASKS},
                           exposures={t: dict.fromkeys(('base', 'relevant', 'irrelevant'), '0'*64)
                                      for t in decision.TASKS})
            for j in decision.e14_lock.jobs() if j['arm'] != 'prefix'}


def test_real_matched_bootstrap_and_degenerate_fallback():
    scores = panel()
    for key, score in scores.items():
        if key.endswith('-J'):
            score['cells']['early']['en-es'] = cell(edited=(1 << 128)-1)
    report = decision.analyze(scores)
    json.dumps(report, allow_nan=False)
    assert report['competitive_at'] == []
    assert report['confidence']['width_pp'] == decision.precision.fallback(5, 256)
    assert report['C'] == report['P']
    c = report['C']
    assert c['engineering_pass'] and not c['failed'] and len(c['unresolved']) == 6
    paired = c['contrasts']['J-S paired']
    assert (paired['lower'], paired['upper'], paired['world_only_sd']) == (-100, 100, 0)
    edit = c['contrasts']['J-S all-four']
    assert edit['delta_pp'] == -6.25
    assert edit['world_only_sd'] == pytest.approx(6.25/16, rel=.02)
    assert edit['discordance']['early']['en-es']['s_only'] == [128]*5
    assert c['arms']['J']['cross_language_penalty_pp']['all_four'] == 12.5


def test_pairing_floors_controls_and_no_max_t_pass(monkeypatch):
    scores = panel()
    for j in decision.e14_lock.jobs():
        if j['arm'] == 'prefix':
            continue
        score = scores[j['key']]
        score['exposures']['variables']['relevant'] = f'{1:064x}'
        if j['endpoint'] == 'P':
            if j['arm'] == 'S':
                score['cells']['one']['es-en'] = cell(0, form=FULL >> 3)
                score['cells']['variables']['en-es'] = cell(FULL ^ 1)
            if j['arm'] == 'J0':
                score['cells']['late']['es-es'] = cell(0)
        elif j['arm'] == 'S' and j['seed'] == 14000:
            for t in ('early', 'late'):
                for d in decision.ROUTES:
                    score['cells'][t][d] = cell(0)

    def diagnostic(x, rng, draws):
        assert x.shape == (5, 2, 256, 2, 6) and draws == 50000
        assert rng.random() == np.random.default_rng(14916).random()
        assert (x[0, :, :, 0] == 100).all() and not x[..., 1, :].any()
        return np.zeros((2, 6)), np.ones(2, bool), np.zeros((2, 6))

    monkeypatch.setattr(decision.precision, 'bootstrap', diagnostic)
    report = decision.analyze(scores)
    c, p = report['C'], report['P']
    assert len(c['engineering_failures']) == 2 + 8*6
    gap = c['contrasts']['M+-S paired']
    assert gap['by_seed'] == [100, 0, 0, 0, 0]
    assert gap['leave_one_out'] == [0, 25, 25, 25, 25]
    assert gap['between_sd'] == pytest.approx(np.sqrt(2000))
    assert gap['delta_pp'] == 20 and gap['decision'] == 'inconclusive'
    assert len(p['unresolved']) == 6 and len(p['engineering_failures']) == 7
    assert p['arms']['S']['branch']['paired'] == 100
    assert p['arms']['S']['control_strata_counts']['variables']['relevant_only']['paired'] == 15
    assert p['descriptive_branch_pp']['J0-S']['paired'] == -12.5


def test_inclusive_floors_and_one_world_miss(monkeypatch):
    scores = panel()
    for j in decision.e14_lock.jobs():
        if j['arm'] == 'S' and j['seed'] == 14000:
            for task in ('early', 'late'):
                for route in decision.ROUTES:
                    # 64 missed worlds out of 5*256: exactly 5 pp.
                    missed = 64 + int(j['endpoint'] == 'P' and task == 'late' and route == 'es-es')
                    scores[j['key']]['cells'][task][route] = cell(FULL >> missed)
    monkeypatch.setattr(decision.precision, 'bootstrap', lambda *_: (None, None, np.zeros((2, 6))))
    report = decision.analyze(scores)
    assert report['C']['engineering_pass'] and not report['C']['competitive']
    assert report['C']['arms']['S']['branch']['paired'] == 95
    assert len(report['P']['engineering_failures']) == 7


def test_reject_incomplete_or_inconsistent():
    scores = panel()
    key = next(iter(scores))
    with pytest.raises(ValueError):
        decision.analyze({k: v for k, v in scores.items() if k != key})
    score = scores[key]
    routes = score['cells']['late']
    original = routes.pop('en-en')
    with pytest.raises(ValueError):
        decision.analyze(scores)
    for bad in [dict(original, form=42), dict(original, bits=dict(original['bits'], paired='0'*64)),
                dict(original, exhausted_bits={}), dict(original, form_bits=dict(original['form_bits'], a='0'))]:
        routes['en-en'] = bad
        with pytest.raises(ValueError):
            decision.analyze(scores)
    routes['en-en'] = original
    score['exposures']['one']['base'] = f'{1:064x}'
    with pytest.raises(ValueError, match='Unmatched'):
        decision.analyze(scores)
