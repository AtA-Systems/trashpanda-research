"""Design checks, not a 14F execution or scoring permit."""
from collections import Counter

import pytest

from scripts import e14_lock, e14e_plan, e14f_design


def test_proposal_is_disjoint_complete_and_first_attempt_only():
    plan = e14f_design.design()
    assert plan['status'] == 'proposal'
    assert e14_lock.digest(plan) == 'e8ef36783407c849570fe17a96ab997282a87273ad646b58c924fe8aec237ea3'
    jobs = plan['jobs']
    earlier = {t['seed'] for t in e14_lock.jobs() + e14_lock.refits() + e14e_plan.trials()}
    seen = set()
    for t in jobs:
        assert t['seed'] not in earlier and t['seed'] != plan['test_seed']
        assert t['key'] not in seen and (t['parent'] is None or t['parent'] in seen)
        seen.add(t['key'])
        s = plan['schedules'][t['stage']]
        assert t['start'] < min(s['checks']) and s['checks'][-1] == s['saves'][-1] == t['end']
        assert set(s['saves']) <= set(s['checks'])
    assert Counter(t['stage'] for t in jobs) == {'prefix': 5, 'S': 5, 'refit': 20}
    assert len({t['deck'] for t in jobs}) == 25  # only prefix and its continuation share a deck
    for parent in (t for t in jobs if t['stage'] == 'S'):
        roles = [t for t in jobs if t['parent'] == parent['key']]
        assert [(t['role'], t['language']) for t in roles] == [
            ('encoder', 'en'), ('encoder', 'es'), ('decoder', 'en'), ('decoder', 'es')]
        for t in roles:
            assert t['routes'] == parent['routes'] != t['deck']
            assert t['updates'] == (parent['end']-parent['start'])//2 == 8364
            assert t['schedule'] == ('stable' if t['role'] == 'encoder' else 'cosine')
    assert all(t['schedule'] == 'cosine' for t in jobs[:10])
    assert plan['totals'] == dict(updates=263420, presentations=16858880, saves=110, checks=245,
                                  questions=3584, path_outcomes=376320)
    for t in jobs:
        marks = [t['start'], *plan['schedules'][t['stage']]['saves']]
        assert marks == sorted(set(marks))
        assert max(b-a for a, b in zip(marks, marks[1:])) <= {'S': 4000, 'prefix': 625, 'refit': 6000}[t['stage']]
        if t['stage'] == 'refit':
            assert all(m % 4 == 0 for m in marks)


def test_one_hop_has_no_padding_or_fictitious_edits():
    plan = e14f_design.design()
    questions = plan['panel']['questions_per_world']
    assert questions == dict(one=2, early=4, late=4, variables=4)
    assert sum(questions.values()) * 256 * 21 * 5 == plan['totals']['path_outcomes']
    for g, count in questions.items():
        threshold = plan['panel']['form_minimum'][g]
        assert 100*(threshold-1) < 99*5*256*count <= 100*threshold


def test_certificate_miss_even_with_perfect_swaps_and_gate_priority():
    inputs = dict(valid=True, incumbents_ok=True, swaps_ok=True, certificates=[True]*10)
    assert e14f_design.verdict(**inputs) == 'pass'
    inputs['certificates'][0] = False
    assert e14f_design.verdict(**inputs) == 'fail'
    inputs['incumbents_ok'] = False
    assert e14f_design.verdict(**inputs) == 'inconclusive'
    inputs['certificates'].pop()
    assert e14f_design.verdict(**inputs) == 'invalid/incomplete'


@pytest.mark.parametrize('index', [10, 11, 12, 13])
def test_seal_to_partner_and_certificate_join(index):
    job = e14f_design.design()['jobs'][index]
    name = f"{job['role']}-fresh-{job['language']}"
    identity = dict(job=job['key'], parent=job['parent'], parent_sha='1'*64, checkpoint_sha='2'*64,
                    anchor_sha='3'*64, tokenizer_sha='4'*64, component_sha='5'*64,
                    manifest_sha='6'*64, validation_slice_sha='7'*64)
    cert = dict(identity, measurements='fixture') if job['role'] == 'encoder' else None
    sealed = dict(identity, certificate_sha=e14_lock.digest(cert) if cert else None)
    hashes = {name: '5'*64, name+'-tokenizer': '4'*64, 'anchor': '3'*64}
    score = dict(parent=job['parent'], parent_sha='1'*64, partner_hashes=hashes,
                 manifest_sha='6'*64, refit_checkpoints={name: '2'*64})
    check = e14f_design.check_refit_link
    check(job, sealed, score, cert)
    for field in hashes:
        with pytest.raises(ValueError):
            check(job, sealed, dict(score, partner_hashes=hashes | {field: 'f'*64}), cert)
    for change in (dict(parent_sha='a'*64), dict(manifest_sha='f'*64),
                   dict(refit_checkpoints={name: 'c'*64})):
        with pytest.raises(ValueError):
            check(job, sealed, score | change, cert)
    if cert:
        with pytest.raises(ValueError):
            check(job, sealed, score, dict(cert, measurements='edited'))
        for field in identity:
            other = cert | {field: 'b'*64}
            with pytest.raises(ValueError):
                check(job, dict(sealed, certificate_sha=e14_lock.digest(other)), score, other)
    else:
        with pytest.raises(ValueError):
            check(job, sealed, score, identity)


def test_stable_uses_absolute_route_clock_and_strict_certificate():
    p = next(t for t in e14_lock.jobs() if t['arm'] == 'S' and t['endpoint'] == 'C')
    peak = p['recipe'][0]
    for step in (2501, 3336):
        assert e14e_plan.rate(p, 'stable', step) == e14e_plan.rate(p, 'baseline', step) < peak
    for step in (3337, 15882):
        assert e14e_plan.rate(p, 'stable', step) == peak
    assert 0 < e14e_plan.rate(p, 'stable', 15883) < peak
    assert e14e_plan.rate(p, 'stable', 19228) == 0
    good = dict(loss=.00099, max_slot_mse=.00499, wrong_validity=0)
    assert e14e_plan.certified(good)
    for change in (dict(loss=.001), dict(max_slot_mse=.005), dict(wrong_validity=1)):
        assert not e14e_plan.certified(good | change)


def test_t4_analogue_counts_scoped_work_once():
    costs = e14f_design.forecast()
    assert costs['allowance_seconds'] == dict(cold_start=300, prefix_drill=120, certificates=100,
                                            additional_cold_parent_restores=320)
    assert costs['removed_seconds'] == dict(checks=1139.22, saves=2334.25)
    seconds = (sum(costs['historical_seconds'].values()) - sum(costs['removed_seconds'].values())
               + sum(costs['allowance_seconds'].values()))
    assert round(seconds/3600, 3) == costs['scenario_hours'] == 2.968
    assert costs['scenario_hours'] < costs['proposed_cap_hours'] == 5


def test_proposed_integer_boundaries_match_inherited_14d_gates():
    # Synthetic evidence through the historical reducer, not through a 14F runner.
    from scripts import e14_d_decision
    from test_e14_d_decision import scores
    from test_e14_decision import cell, FULL

    for criterion, allowed, violation in [
        ('individual breaks', 12, 'fail'), ('total breaks', 25, 'fail'),
        ('cross-language gap', 25, 'inconclusive'), ('structured misses', 38, 'inconclusive'),
        ('paired gap', 64, 'inconclusive'), ('swap paired gap', 64, 'fail'),
        ('form misses', 51, 'fail'), ('incumbent form misses', 51, 'inconclusive'),
    ]:
        for total in (allowed, allowed + 1):
            record, main, swaps = scores()
            for i, key in enumerate(swaps):
                n = total // 5 + (i < total % 5)
                if criterion == 'individual breaks':
                    n = total if i == 0 else 0
                extra = swaps[key]['result']['cells']['early']
                incumbent = main[key]['result']['cells']['early']
                path = 'encoder-en-es'
                if criterion == 'structured misses':
                    extra['structured-original'] = cell(FULL >> n)
                elif criterion == 'cross-language gap':
                    incumbent['en-es'] = cell(FULL >> n)
                elif criterion == 'paired gap':
                    incumbent['en-es'] = incumbent['en-en'] = cell(FULL >> n)
                elif criterion == 'swap paired gap':
                    # Share ten misses per parent so at most three are new breaks.
                    incumbent['en-es'] = incumbent['en-en'] = cell(FULL >> 10)
                    extra[path] = cell(FULL >> n)
                elif criterion.endswith('form misses'):
                    row = incumbent['en-es'] if criterion.startswith('incumbent') else extra[path]
                    row['form_bits']['a'] = f'{FULL >> n:064x}'
                    row['form'] -= n
                else:
                    extra[path] = cell(FULL >> n)
            result = e14_d_decision.analyze(record, main, swaps)
            assert result['decision'] == ('pass' if total == allowed else violation), criterion
