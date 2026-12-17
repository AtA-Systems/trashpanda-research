"""14F design audit only. No world generation, models, run locks or allocation."""
import gzip
import json
import re
from pathlib import Path

from scripts import e14_lock, e14e_plan


QUESTIONS = {'one': 2, 'early': 4, 'late': 4, 'variables': 4}


def schedules():
    """Absolute ticks. Refit saves end on balanced four-route boundaries."""
    return {
        'prefix': dict(checks=sorted([*range(250, 2501, 250), 625, 1875]),
                       saves=[250, 625, 1250, 1875, 2500]),
        'S': dict(checks=[4000, 6000, 8000, 10864, 12000, 14000, 16000, 17000, 19228],
                  saves=[4000, 8000, 12000, 16000, 19228]),
        'refit': dict(checks=list(e14e_plan.CHECKS), saves=[8000, 14000, 19228]),
    }


def form_minimum(task):
    return (99 * 5 * 256 * QUESTIONS[task] + 99) // 100


def verdict(*, valid, incumbents_ok, swaps_ok, certificates):
    """Design truth table only. Inputs must come from independently verified evidence."""
    if (valid is not True or type(incumbents_ok) is not bool or type(swaps_ok) is not bool
            or not isinstance(certificates, list) or len(certificates) != 10
            or any(type(c) is not bool for c in certificates)):
        return 'invalid/incomplete'
    if not incumbents_ok:
        return 'inconclusive'
    return 'pass' if swaps_ok and all(certificates) else 'fail'


def check_refit_link(job, sealed, scored, certificate):
    """One design-level join after seal/receipt and metric verification, not a reducer.

    `scored` is the matching parent's replacement result, not a training receipt.
    The seal commits the certificate digest; the certificate never embeds its own seal.
    """
    role, lang = job['role'], job['language']
    if (job['stage'] != 'refit' or role not in ('encoder', 'decoder') or lang not in ('en', 'es')
            or sealed['job'] != job['key'] or sealed['parent'] != job['parent']
            or scored['parent'] != job['parent'] or scored['parent_sha'] != sealed['parent_sha']):
        raise ValueError('Unexpected refit or parent')
    name = f'{role}-fresh-{lang}'
    hashes = scored['partner_hashes']
    fields = ('checkpoint_sha', 'parent_sha', 'anchor_sha', 'tokenizer_sha', 'component_sha',
              'manifest_sha', 'validation_slice_sha')
    if (not all(re.fullmatch('[0-9a-f]{64}', sealed[k]) for k in fields)
            or scored['manifest_sha'] != sealed['manifest_sha']
            or scored['refit_checkpoints'][name] != sealed['checkpoint_sha']
            or hashes[name] != sealed['component_sha'] or hashes[name+'-tokenizer'] != sealed['tokenizer_sha']
            or hashes['anchor'] != sealed['anchor_sha']):
        raise ValueError('Unexpected component, tokenizer or Anchor')
    if role == 'decoder':
        if certificate is not None or sealed['certificate_sha'] is not None:
            raise ValueError('Unexpected decoder certificate')
    elif (not isinstance(certificate, dict) or sealed['certificate_sha'] != e14_lock.digest(certificate)
          or certificate['job'] != job['key'] or certificate['parent'] != job['parent']
          or any(certificate[k] != sealed[k] for k in fields)):
        raise ValueError('Certificate is not bound to this refit')


def design():
    # Copy geometry, not identities, deadlines or trained states. Only C/S and its prefix.
    source = e14_lock.jobs()
    group = [t for t in source if t['endpoint'] == 'C' and t['seed'] == 14000]
    geometry = {t['arm']: t for t in group}
    refits = e14_lock.refits()[:4]
    cadence = schedules()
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
    totals = {k: sum(len(cadence[t['stage']][k]) for t in jobs) for k in ('checks', 'saves')}
    size = geometry['S']['size']
    stage = geometry['S']
    rates = {arm: e14_lock.digest([e14e_plan.rate(stage, arm, s).hex()
                                  for s in range(stage['start']+1, stage['end']+1)])
             for arm in ('baseline', 'stable')}
    questions = 256 * sum(QUESTIONS.values())
    return dict(study='14F', version=2, status='proposal', software=e14_lock.SOFTWARE, pools=e14_lock.POOLS,
                test_seed=17200, worlds_per_task=256, batch=size, recipe=stage['recipe'],
                panel=dict(questions_per_world=QUESTIONS.copy(), task_order=list(QUESTIONS),
                           method='ordered-rejection-v2', attempts_per_task=1_000_000,
                           form_minimum={g: form_minimum(g) for g in QUESTIONS}),
                postfork_rate_hex_digests=rates, jobs=jobs, schedules=cadence,
                totals=dict(**totals, updates=updates, presentations=updates*size,
                            questions=questions, path_outcomes=questions*21*5))


def forecast():
    """Reprice the historical serial analogue, retaining uninstrumented costs."""
    path = Path(__file__).resolve().parents[1]/'reports/cognition/e14pc/evidence.json.gz'
    with gzip.open(path, 'rt') as f:
        evidence = json.load(f)
    trace = evidence['trace']

    def at(kind, key=None, scope=None):
        return next(x['time'] for x in trace if x['event'] == kind and
                    (key is None or (x.get('key'), x.get('scope')) == (key, scope)))

    matched = [t for t in e14_lock.jobs() if t['endpoint'] == 'C' and t['arm'] in ('prefix', 'S')]
    parents = [t['key'] for t in matched if t['arm'] == 'S']
    fit = [t['key'] for t in matched]
    cadence = schedules()
    stages = {t['key']: t['arm'] for t in matched}
    stages.update({t['key']: 'refit' for t in e14_lock.refits()})
    saved = dict(checks=0., saves=0.)
    for key, stage in stages.items():
        for name, rows, metric in [
            ('checks', evidence['histories'][key], 'validation_seconds'),
            ('saves', [x for x in trace if x['event'] == 'published' and x['key'] == key], 'seconds'),
        ]:
            keep = set(cadence[stage][name])
            steps = {r['step'] for r in rows}
            if len(steps) != len(rows) or not keep <= steps:
                raise ValueError(f'Historical timings cannot price {key}/{name}')
            saved[name] += sum(r[metric] for r in rows if r['step'] not in keep)
    historical = dict(parents=sum(at('terminal', k)-at('begin', k) for k in fit),
                      refits_and_seal=at('sealed')-at('replacement_gate'),
                      score_setup_with_one_restore=at('claim')-at('sealed'),
                      incumbents=sum(at('scored', k, 'main')-at('claim', k, 'main') for k in parents),
                      swaps=at('complete')-at('main_complete'), release=trace[-1]['time']-at('complete'))
    # Planning allowances, NOT timings. Don't also charge the old startup interval.
    allowances = dict(cold_start=300, prefix_drill=120, certificates=10*10,
                      additional_cold_parent_restores=4*80)
    total = sum(historical.values()) - sum(saved.values()) + sum(allowances.values())
    return dict(historical_seconds={k: round(v, 2) for k, v in historical.items()},
                removed_seconds={k: round(v, 2) for k, v in saved.items()},
                allowance_seconds=allowances, scenario_hours=round(total/3600, 3), proposed_cap_hours=5)


if __name__ == '__main__':
    plan = design()
    print(json.dumps(dict(plan=plan, plan_sha256=e14_lock.digest(plan), forecast=forecast()), indent=2))
