"""14F design audit only. No world generation, models, run locks or allocation."""
import gzip
import json
from pathlib import Path

from scripts import e14_confirmation, e14_lock, e14_plan, e14e_plan


def design():
    # Copy geometry, not identities, deadlines or trained states. Only C/S and its prefix.
    source = e14_lock.jobs()
    group = [t for t in source if t['endpoint'] == 'C' and t['seed'] == 14000]
    geometry = {t['arm']: t for t in group}
    parent_checks = e14_confirmation.checks(group)
    refits = e14_lock.refits()[:4]
    checks = {k: parent_checks[k] for k in ('prefix', 'S')}
    checks['refit'] = e14_plan.checks(dict(refits[0], arm='14D'))
    schedules = {k: dict(checks=points, saves=sorted(saves)) for k, (points, saves) in checks.items()}
    jobs = []
    for seed in range(17000, 17005):
        prefix, parent = f'14F-{seed}-prefix', f'14F-{seed}-S'
        for stage, key, dependency in [('prefix', prefix, None), ('S', parent, prefix)]:
            t = geometry[stage]
            jobs.append(dict(key=key, stage=stage, seed=seed, parent=dependency, deck=100000+seed,
                             routes=100000+seed, start=t['start'], end=t['end'],
                             updates=t['end']-t['start'], schedule='cosine'))
    for parent in [t for t in jobs if t['stage'] == 'S']:
        for i, t in enumerate(refits):
            seed = 17100 + 4*(parent['seed']-17000) + i
            jobs.append(dict(key=f'14F-refit-{seed}', stage='refit', seed=seed, parent=parent['key'],
                             deck=100000+seed, routes=parent['routes'], role=t['role'], language=t['language'],
                             start=t['start'], end=t['end'], updates=t['updates'],
                             schedule='stable' if t['role'] == 'encoder' else 'cosine'))
    updates = sum(t['updates'] for t in jobs)
    totals = {k: sum(len(schedules[t['stage']][k]) for t in jobs) for k in ('checks', 'saves')}
    size = geometry['S']['size']
    stage = geometry['S']
    rates = {arm: e14_lock.digest([e14e_plan.rate(stage, arm, s).hex()
                                  for s in range(stage['start']+1, stage['end']+1)])
             for arm in ('baseline', 'stable')}
    return dict(study='14F', status='proposal', software=e14_lock.SOFTWARE, pools=e14_lock.POOLS,
                test_seed=17200, worlds_per_task=256, batch=size, recipe=stage['recipe'],
                postfork_rate_hex_digests=rates, jobs=jobs, schedules=schedules,
                totals=dict(**totals, updates=updates, presentations=updates*size))


def forecast():
    """Serial timing analogue: sum exactly the historical jobs in scope, not all 14B–D."""
    path = Path(__file__).resolve().parents[1]/'reports/cognition/e14pc/evidence.json.gz'
    with gzip.open(path, 'rt') as f:
        trace = json.load(f)['trace']  # published, sanitized event metadata only used below

    def at(kind, key=None, scope=None):
        return next(x['time'] for x in trace if x['event'] == kind and
                    (key is None or (x.get('key'), x.get('scope')) == (key, scope)))

    matched = [t for t in e14_lock.jobs() if t['endpoint'] == 'C' and t['arm'] in ('prefix', 'S')]
    parents = [t['key'] for t in matched if t['arm'] == 'S']
    fit = [t['key'] for t in matched]
    parts = dict(startup=at('begin')-at('authorized'),
                 parents=sum(at('terminal', k)-at('begin', k) for k in fit),
                 refits_and_seal=at('sealed')-at('replacement_gate'),
                 score_setup_with_one_restore=at('claim')-at('sealed'),
                 incumbents=sum(at('scored', k, 'main')-at('claim', k, 'main') for k in parents),
                 swaps=at('complete')-at('main_complete'), release=trace[-1]['time']-at('complete'))
    return dict(seconds={k: round(v, 2) for k, v in parts.items()},
                scenario_hours=round(sum(parts.values())/3600, 3), proposed_cap_hours=5)


if __name__ == '__main__':
    plan = design()
    print(json.dumps(dict(plan=plan, plan_sha256=e14_lock.digest(plan), forecast=forecast()), indent=2))
