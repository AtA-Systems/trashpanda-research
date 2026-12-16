"""Recompute the closed 14A validation summary and the P+C budget screen offline."""
import gzip
import json
from statistics import mean

import numpy as np

from scripts import e14_plan as plan, e14_confirmation as pc, e14_precision as precision
from scripts.e14_forecast import ROOT
from scripts.e14_replacement_plan import replacements
from scripts.e14_sensitivity import sensitivity


def stress(summary):
    """Design-only Gaussian sensitivity at parity, not a coverage calibration."""
    seed, draws = 14915, 50000
    rng = np.random.default_rng(seed)
    sd = np.asarray(summary['planning_seed_sd_pp'])
    world = np.asarray(summary['projected_world_se_pp'])
    rows = []
    for row in summary['scenarios']:
        n = row['seeds']
        se = np.sqrt(sd**2 / n + world**2)
        for rho in (0., .9):
            noise = (np.sqrt(rho)*rng.standard_normal((draws, 1)) +
                     np.sqrt(1-rho)*rng.standard_normal((draws, 6))) * se
            result = precision.decisions(noise, row['bonf_t_half_width_pp'])
            rows.append(dict(blocks=n, correlation=rho,
                             six_pass=int((result == 'competitive').all(axis=1).sum()),
                             any_unresolved=int((result == 'inconclusive').any(axis=1).sum()),
                             bounded_half_width_pp=precision.fallback(n, row['worlds_per_task'])))
    return dict(seed=seed, draws=draws, parity=rows)


def expenses(ledger):
    costs = {}
    for phase in ('screen', 'sweep'):
        jobs = [j for j in ledger['jobs'] if (j['trial']['seed'] == plan.QUALITY) == (phase == 'screen')]
        trials = [j['trial'] for j in jobs]
        work = {t['key']: (t['end']-t['start'])*t['size'] for t in trials}
        flops = sum(work[t['key']]*pc.BLOCK[t['arm']]//64 for t in trials)
        logical = flops + (sum(t['start'] > 0 for t in trials) -
                           sum(t['arm'] == 'prefix' for t in trials))*plan.COST['prefix']
        histories = [h for j in jobs for h in j['history']]
        costs[phase] = dict(physical_updates=sum(t['end']-t['start'] for t in trials),
                            physical_rows=sum(work.values()), physical_flops=flops,
                            logical_flops=logical, checks=len(histories),
                            train_seconds=sum(h['train_seconds'] for h in histories),
                            validation_seconds=sum(h['validation_seconds'] for h in histories))
    costs['uncommitted_tail'] = dict(updates=1415, rows=1415*64, flops=1415*pc.BLOCK['M+'])
    publications = [e for e in ledger['events'] if e['event'] == 'published']
    costs['all_publications'] = dict(count=len(publications), seconds=sum(e['seconds'] for e in publications),
                                     payload_bytes=sum(e['bytes'] for e in publications))
    return costs


def report(ledger):
    from scripts.e14_ledger import verify
    verify(ledger)
    base, events = ledger['base'], ledger['events']
    release = max(e['time'] for e in events if e['event'] == 'released')
    jobs = [j for j in ledger['jobs'] if j['trial']['seed'] in plan.SEEDS]
    records = [dict(trial=j['trial'], pools=base['pools'], terminal=j['history'][-1])
               for j in jobs if j['trial']['arm'] != 'prefix']
    variation = sensitivity(records)
    selection = variation['measured']['selection']
    configs = {a: s['index'] for a, s in selection.items()}
    timing = {}
    for arm in pc.STAGES:
        group = [j for j in jobs if j['trial']['arm'] == arm]
        h = [row for job in group for row in job['history']]
        updates = sum(j['trial']['end'] - j['trial']['start'] for j in group)
        timing[arm] = dict(step_seconds=sum(r['train_seconds'] for r in h)/updates,
                           eval_seconds=mean(r['validation_seconds'] for r in h))
    keys = {j['trial']['key'] for j in jobs}
    publication = mean(e['seconds'] for e in events if e['event'] == 'published' and e['key'] in keys)
    remaining = base['deadline'] - release
    forecasts = []
    for n in (5, 10, 20):
        # Per terminal: restore, initialize, score and profile. Plus shared setup/lock audit.
        overhead = n * len(plan.ARMS) * 2 * 60 + 600
        estimate = pc.feasibility(64, n, timing, publication, remaining=remaining, overhead=overhead)
        forecasts.append(dict(blocks=n, overhead_seconds=overhead, **estimate))
    proposed = pc.trials(64, 5, configs)
    return dict(expenses=expenses(ledger), elapsed_seconds=release-base['start'], remaining_at_release_seconds=remaining,
                publication_seconds=publication, stage_seconds=timing, forecasts=forecasts,
                variation=variation, stress=stress(variation),
                candidate_only=dict(main=proposed, replacement=replacements(proposed)))


if __name__ == '__main__':
    with gzip.open(ROOT / 'ledger.json.gz') as f:
        print(json.dumps(report(json.load(f)), indent=2, allow_nan=False))
