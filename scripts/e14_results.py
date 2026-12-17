"""Rebuild 14B–D results from sealed masks and validation logs, without inference."""
import gzip
import json
from pathlib import Path
from statistics import mean

from scripts import e14_confirmation as pc, e14_d_decision as swaps, e14_d_ledger as ledger
from scripts import e14_decision as decision, e14_lock as lock, e14_plan as plan

ROOT = Path(__file__).resolve().parents[1] / 'reports/cognition/e14pc'
AXES = ('examples', 'flops', 'elapsed_s')
METRICS = ('paired', 'all_four')


def require(ok, label):
    if not ok:
        raise ValueError(label)


def check(data):
    trace, seal = data['trace'], data['seal']
    lock.check_seal(seal)
    require(set(data['histories']) == set(seal['hashes']), 'history set')
    require(trace[-1]['event'] == 'released' and trace[-1]['time'] < lock.DEADLINE, 'release')
    claims, done, terminal = set(), set(), set()
    sealed = False
    for event in trace:
        kind, key = event['event'], event.get('key')
        if kind == 'terminal':
            require(not sealed and key not in terminal, key)
            terminal.add(key)
        if kind == 'sealed':
            require(not sealed and terminal == set(seal['hashes']) and event['sha'] == lock.digest(seal), 'seal')
            sealed = True
        if kind in ('claim', 'scored'):
            scope = event['scope']
            pair = (scope, key)
            row = data['scores'][scope][key]
            if kind == 'claim':
                require(sealed and pair not in claims, pair)
                claims.add(pair)
            else:
                require(pair in claims and pair not in done and lock.digest(row) == event['sha'], pair)
                done.add(pair)
    require(claims == done and len(done) == 55, 'incomplete scoring')
    for t in lock.jobs() + lock.refits():
        key = t['key']
        if 'endpoint' in t:
            group = [u for u in lock.jobs() if (u['seed'], u['endpoint']) == (t['seed'], t['endpoint'])]
            points, saves = pc.checks(group)[t['arm']]
        else:
            points, saves = plan.checks(dict(t, arm='14D'))
        pubs = [e for e in trace if e['event'] == 'published' and e['key'] == key]
        require([e['step'] for e in pubs] == sorted(saves) and pubs[-1]['sha'] == seal['hashes'][key], key)
        require([r['step'] for r in data['histories'][key]] == list(points), key)


def curve(t, history, trace, prefix):
    events = [r for r in trace if r.get('key') == t['key']]
    start = next(r['time'] for r in events if r['event'] == 'begin')
    times = {r['step']: r['time'] for r in events if r['event'] == 'validation'}
    duration = next(r['time'] for r in events if r['event'] == 'terminal') - start
    summary = dict(stage_seconds=duration, stage_flops=t['stage_flops'], standalone_flops=t['standalone_flops'],
                   train_seconds=sum(x['train_seconds'] for x in history),
                   validation_seconds=sum(x['validation_seconds'] for x in history),
                   peak_bytes=max(x['train_peak_bytes'] for x in history))
    if t['arm'] == 'prefix':
        return summary
    series = []
    for x in history:
        step = x['step']
        fraction = (step-t['start']) / (t['end']-t['start'])
        row = dict(examples=64*step, flops=t['standalone_flops'] - (1-fraction)*t['stage_flops'],
                   elapsed_s=prefix+times[step]-start, step=step, loss_gap=x['train_loss']-x['loss'])
        for metric in METRICS:
            count = sum(c[metric] for task in ('early', 'late') for c in x['cells'][task].values())
            require(x[metric] == count, t['key'])
            row[metric] = count*100/1024
        series.append(row)
    summary['points'] = series
    summary['first_sustained'] = next((r for i, r in enumerate(series[:-2]) if all(
        p['paired'] >= 95 and p['all_four'] >= 90 for p in series[i:i+3])), None)
    for axis in AXES:
        stats = summary[axis] = {}
        for m in METRICS:
            area = sum((a[m]+b[m])*(b[axis]-a[axis])/2 for a, b in zip(series, series[1:]))
            a, b = series[-2:]
            stats[m] = dict(normalized_auc=area/(b[axis]-series[0][axis]),
                            last_slope_pp_per_unit=(b[m]-a[m])/(b[axis]-a[axis]))
    return summary


def render(curves):
    colors = dict(zip(decision.ARMS, ['#00735c', '#8046bd', '#2474be', '#c74207', '#555555']))
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1170 1010" font-family="sans-serif" font-size="15">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<text x="20" y="27">Branching validation accuracy (%) · one line per seed · no pre-language scores</text>']
    for i, (a, color) in enumerate(colors.items()):
        svg.append(f'<text x="{740+i*80}" y="27" fill="{color}" font-weight="bold">{a}</text>')
    for i, (ep, m) in enumerate((ep, m) for ep in ('P', 'C') for m in METRICS):
        lines = [(k.split('-')[-1], c['points']) for k, c in curves.items() if k.startswith(ep) and 'points' in c]
        for j, axis in enumerate(AXES):
            x, y = 45 + j*385, 78 + i*235
            limit = max(p[-1][axis] for _, p in lines)
            svg.append(f'<text x="{x}" y="{y-13}">{ep} · {m} · {axis} (0–{limit:.3g})</text>')
            for pct in (0, 50, 100):
                h = y+170-1.7*pct
                svg.append(f'<path d="M{x} {h}h320" stroke="#ccc"/><text x="{x-5}" y="{h+4}" text-anchor="end">{pct}</text>')
            for a, points in lines:
                path = ' '.join(f'{x+320*p[axis]/limit:.2f},{y+170-1.7*p[m]:.2f}' for p in points)
                svg.append(f'<polyline points="{path}" stroke="{colors[a]}" opacity="0.65" fill="none"/>')
    return '\n'.join(svg+['</svg>'])+'\n'


def main():
    with gzip.open(ROOT/'evidence.json.gz') as f:
        data = json.load(f)
    check(data)
    seal, histories, scores = data['seal'], data['histories'], data['scores']
    result = decision.analyze({k: v['result'] for k, v in scores['main'].items()})
    result['replacement'] = swaps.analyze(seal, scores['main'], scores['replacement'])
    result['refits'] = ledger.verify(seal, {k: v for k, v in histories.items() if k.startswith('14D')})
    curves = result['learning'] = {}
    for t in lock.jobs():
        key = t['key']
        if t['arm'] == 'prefix':
            prefix = 0
        elif t['start']:
            prefix = curves[f"{t['endpoint']}-b64-{t['seed']}-0-prefix"]['stage_seconds']
        else:
            prefix = 0
        curves[key] = curve(t, histories[key], data['trace'], prefix)
    result['inference'] = {}
    for ep in ('P', 'C'):
        for arm in decision.ARMS:
            profiles = [r['profile'] for k, r in scores['main'].items() if k.startswith(ep) and k.endswith('-'+arm)]
            for size in ('1', '32'):
                rows = [p['routes'][route][size] for p in profiles for route in decision.ROUTES]
                require(len(rows) == 20 and all(len(r['samples_ms']) == 12 for r in rows), 'profiling')
                result['inference'][f'{ep}/{arm}/{size}'] = dict(
                    mean_p50_ms=mean(r['latency_ms']['p50'] for r in rows),
                    answers_per_second=mean(r['answers_per_second'] for r in rows),
                    actual_flops=mean(r['flops_per_answer']['actual']['total'] for r in rows),
                    fixed_flops=mean(r['flops_per_answer']['fixed']['total'] for r in rows))
    (ROOT/'curves.svg').write_text(render(curves))
    (ROOT/'results.json').write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
