"""Recompute the 14A validation projections without torch, checkpoints or scoring."""
from hashlib import sha256
import json
import math
from statistics import mean

from scripts.e14_forecast import ROOT, forecast, verify
from scripts.e14_scale_report import checked, summarize
from scripts.e14_plan import ARMS, checks, jobs


def report():
    raw = (ROOT / 'p3.json').read_bytes()
    if sha256(raw).hexdigest() != 'a79104552e159efbf03afa6ccc25374c36df5f49c562975bfac42739ca3dce52':
        raise ValueError('P3 transfer digest mismatch')
    panel = json.loads(raw)
    if panel['device'] != 'Tesla T4' or panel['batch'] != 512 or panel['rows'] != 2048:
        raise ValueError('Wrong P3 panel')
    seconds = {}
    for arm in ARMS:
        r = panel['stages'][arm]
        times = r['seconds']
        if (r['answers_per_pass'] != 8192 or r['mismatches'] or
                any(len(v) != 2 or min(v) <= 0 for v in times.values()) or
                not math.isclose(mean(times['baseline']) / mean(times['optimized']), r['speedup'])):
            raise ValueError(f'Invalid P3 run: {arm}')
        seconds[arm] = mean(times['optimized'])
    drill = json.loads((ROOT / 'drill.json').read_bytes())
    save, load = drill['events']
    if (drill['expected'] != drill['drill'] or save['sha'] != load['sha'] or save['step'] != 4
            or save['key'] != drill['drill']['key'] or save['time'] >= load['time']):
        raise ValueError('Inconsistent recovery receipt')
    p1 = verify()
    costs = json.loads((ROOT / 'batch64.json').read_bytes())['results']
    for stage, evidence in p1['stages'].items():
        for route, trace in evidence['routes'].items():
            scaled = costs[stage][route]
            if scaled['flops'] != 4 * trace['flops'] or scaled['flops'] != sum(scaled['ops'].values()):
                raise ValueError('Cost mismatch')
    workload = forecast(p1)
    p2 = summarize(checked((ROOT/'p2.json').read_bytes()))['sizes']
    result = {}
    for size in (16,64,128):
        phases = {}
        for phase, work in workload.items():
            updates = p2[size]['update_hours'][phase]
            validation = sum(seconds[a]*n for a,n in work['panels_by_arm'].items())/3600
            phases[phase] = dict(update_hours=updates, generation_hours=validation, total=updates+validation)
        result[size] = dict(phases=phases, total=sum(v['total'] for v in phases.values()))
        if size != 128:
            for key, quality in [('screen',True), ('sweep',False)]:
                trials = list(jobs(size,quality))
                result[size][key] = dict(checkpoints=sum(len(checks(t)[1]) for t in trials),
                    generation_hours=sum(seconds[t['arm']]*len(checks(t)[0]) for t in trials
                                         if t['arm']!='prefix')/3600)
    return result


if __name__ == '__main__':
    print(json.dumps(report(), indent=2))
