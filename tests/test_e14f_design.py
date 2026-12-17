"""Design checks, not a 14F execution or scoring permit."""
from collections import Counter

from scripts import e14_lock, e14e_plan, e14f_design


def test_proposal_is_disjoint_complete_and_first_attempt_only():
    plan = e14f_design.design()
    assert plan['status'] == 'proposal'
    assert e14_lock.digest(plan) == '8ba8a9d21f9aaf615746febc1ed8c4c848767089abd456415043bb703fc60eab'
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
    assert plan['totals'] == dict(updates=263420, presentations=16858880, saves=360, checks=1860)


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
    assert all(x > 0 for x in costs['seconds'].values())
    assert round(sum(costs['seconds'].values())/3600, 3) == costs['scenario_hours'] == 3.704
    assert costs['scenario_hours'] < costs['proposed_cap_hours'] == 5


def test_proposed_integer_boundaries_match_inherited_14d_gates():
    # Synthetic evidence through the historical reducer, not through a 14F runner.
    from scripts import e14_d_decision
    from test_e14_d_decision import scores
    from test_e14_decision import cell, FULL

    for criterion, allowed, violation in [
        ('individual breaks', 12, 'fail'), ('total breaks', 25, 'fail'),
        ('cross-language gap', 25, 'inconclusive'), ('structured misses', 38, 'inconclusive'),
        ('paired gap', 64, 'inconclusive'), ('form misses', 51, 'fail'),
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
                elif criterion == 'form misses':
                    extra[path]['form_bits']['a'] = f'{FULL >> n:064x}'
                    extra[path]['form'] -= n
                else:
                    extra[path] = cell(FULL >> n)
            result = e14_d_decision.analyze(record, main, swaps)
            assert result['decision'] == ('pass' if total == allowed else violation), criterion
