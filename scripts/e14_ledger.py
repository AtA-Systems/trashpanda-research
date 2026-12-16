"""Offline 14A evidence check: python -m scripts.e14_ledger.

Publication events carry the generation, state digest and size checked against
all 359 committed journals at export. Each final receipt's identity is
{base, trial, step}; sha and seconds are its checkpoint digest and publication
latency. The digest below binds the public projection, not remote storage or
model bytes. History digests use the same compact sorted JSON encoding.
"""
import gzip
import hashlib
import json
import math
import re
from statistics import mean

from scripts import e14_forecast as forecast, e14_plan as plan, e14_variation as variation

LEDGER = forecast.ROOT / 'ledger.json.gz'
DIGEST = 'e9df3a79f5bb607df0addc91623070acb04218bfbf56f3fd9409597b158648db'
RECOVERED = 'b64-14301-1-M+'


def digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def require(ok, context):
    if not ok:
        raise ValueError(f'14A evidence mismatch: {context}')


def check_history(job, trial):
    key = trial['key']
    rows = job['history']
    steps, saves = plan.checks(trial)
    require(job['trial'] == trial and job['step'] == trial['end'], key)
    require([r['step'] for r in rows] == steps and digest(rows) == job['history_sha256'], key)
    for i, row in enumerate(rows):
        prefix = trial['arm'] == 'prefix'
        parity = not prefix and trial['seed'] == plan.QUALITY and i == 0
        require(row['parity'] is parity, (key, 'parity'))
        for field in ('loss', 'train_loss', 'train_seconds', 'validation_seconds'):
            require(math.isfinite(row[field]) and row[field] > 0, (key, field))
        if prefix:
            require(row['cells'] == {} and row['paired'] is row['all_four'] is None, key)
        else:
            variation._panel(row)  # Recount all 16 cells from the quartet masks.
    return saves


def check_gate(ledger, terminals, publications, event):
    gate = ledger['gate']
    choice = plan.batch_choice(terminals)
    require(choice.items() <= gate.items() and choice['size'] == 64, 'batch choice')
    timings = {}
    for job in ledger['jobs'][:12]:
        t, rows = job['trial'], job['history']
        timings[t['key']] = dict(
            step_seconds=sum(r['train_seconds'] for r in rows) / (t['end'] - t['start']),
            eval_seconds=mean(r['validation_seconds'] for r in rows))
    estimate = plan.estimate(64, timings, mean(p['seconds'] for p in publications))
    available = (ledger['base']['deadline'] - 180 - event['time']) / 3600
    require(math.isclose(estimate, gate['estimated_hours']) and estimate < available
            and abs(available - gate['available_hours']) * 3600 < .01, 'timing gate')


def verify(ledger):
    """Raise on a changed record, incomplete schedule or inconsistent replay."""
    base, events = ledger['base'], ledger['events']
    require(base['deadline'] - base['start'] == 86400, 'allocation')
    times = [base['start'], *(e['time'] for e in events), base['deadline']]
    require(all(a < b for a, b in zip(times, times[1:])), 'clock')
    cursor = iter(events)
    publications = []

    def take(kind, **expected):
        e = next(cursor, {})
        require(e.get('event') == kind and expected.items() <= e.items(), (kind, expected))
        return e

    def allocate():
        take('allocate', deadline=base['deadline'])
        take('hardware', device='Tesla T4', active=1, rate=1.32)

    def publish(job, step):
        e = take('published', key=job['trial']['key'], step=step)
        require(e['seconds'] >= e['upload'] > 0 and e['bytes'] > 0
                and re.fullmatch('[0-9a-f]{64}', e['sha']), 'publication')
        if step == job['step']:
            require(all(e[k] == job[k] for k in ('sha', 'seconds')), 'receipt')
        publications.append(e)
        return e['sha']

    allocate()
    stages = ledger['validation']['stages']
    require(set(stages) == set(plan.ARMS) and all(
        not s['mismatches'] and s['answers_per_pass'] == 8192 for s in stages.values()), 'P3')
    take('p3', ratios={a: s['speedup'] for a, s in stages.items()})
    take('costs')
    for arm, stage in forecast.verify()['stages'].items():
        expected = {route: dict(flops=4 * cell['flops'],
                                ops={k: 4 * n for k, n in cell['ops'].items()})
                    for route, cell in stage['routes'].items()}
        require(ledger['costs']['results'][arm] == expected, (arm, 'FLOPs'))

    drill = ledger['drill']
    dt = plan.job(64, 14900, 0, 'M+')
    require(drill['trial'] == dt and drill['step'] == 4 and drill['history'][0]['step'] == 4
            and digest(drill['history']) == drill['history_sha256']
            and drill['expected'] == drill['replay'], 'fifth update')
    take('ready', key=dt['key'], step=0, initial=drill['initial'])
    take('restored', sha=publish(drill, 4))
    take('ready', key=dt['key'], step=4, initial=drill['initial'])
    take('drill', replay=drill['replay'])

    schedule = [*plan.jobs(16, True), *plan.jobs(64, True), *plan.jobs(64)]
    terminals, parents, forks = {}, {}, {}
    for i, (job, t) in enumerate(zip(ledger['jobs'], schedule, strict=True)):
        if i == 12:
            check_gate(ledger, terminals, publications, take('gate', **ledger['gate']))
        key, initial = t['key'], job['initial']
        saves = check_history(job, t)
        group = t['size'], t['seed']
        if t['arm'] == 'prefix':
            parents[group] = job
        elif t['arm'] in ('S', 'J'):
            parent = parents[group]
            require(parent['step'] == t['start'] and forks.setdefault(group, initial) == initial,
                    (key, 'shared fork'))
            if t['config'] == 2 and t['arm'] == 'S':  # Prefix cache lost with first VM.
                take('restored', sha=parent['sha'])
        take('begin', key=key)
        take('ready', key=key, step=t['start'], initial=initial)
        for row in job['history']:
            step = row['step']
            take('validation', key=key, **{k: row[k] for k in ('step', 'loss', 'paired', 'all_four')})
            if step not in saves:
                continue
            sha = publish(job, step)
            if key == RECOVERED and step == 4000:
                # Six uncommitted observations precede release. Match them to
                # the replayed history without charging duplicate logical steps.
                tail = [r for r in job['history'] if step < r['step'] <= 5415]
                require(len(tail) == 6, 'lost tail')
                for r in tail:
                    take('validation', key=key, step=r['step'], loss=r['loss'],
                         paired=r['paired'], all_four=r['all_four'])
                take('released', active=0, rate=0)
                allocate()
                take('restored', sha=sha)
                take('begin', key=key)
                take('ready', key=key, step=step, initial=initial)
        take('terminal', key=key, initial=initial, terminal=job['terminal'])
        terminals[key] = job['history'][-1]

    require(len(publications) == 359 and len(terminals) == 44, 'coverage')
    require(plan.select(64, terminals) == ledger['selected'], 'selection')
    require(take('sweep_complete')['time'] < base['deadline'] - 180, 'cutoff')
    take('released', active=0, rate=0)
    require(next(cursor, None) is None, 'events after release')
    require(digest(ledger) == DIGEST, 'public ledger digest')


if __name__ == '__main__':
    with gzip.open(LEDGER) as stream:
        verify(json.load(stream))
    print('14A verified: 12 screen + 32 tune, 359 publications, drill, replay and release')
