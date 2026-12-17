"""Portable 14H evidence reduction. Caller authenticates G1, artifacts and replay."""
import math

from scripts import e14g_design, e14h_design as design
from scripts.e14g_decision import WIDTH, _count, _exact, _keys, _local, _originals, _require, _run


def _measurement(x):
    _require(type(x) in (int, float) and math.isfinite(x) and x >= 0, 'Invalid measurement')
    return x


def _diagnostics(row, slot, denominators):
    groups = row['local']['groups']
    peak = max(([task, i] for task in WIDTH for i in range(32)),
               key=lambda p: groups[p[0]]['mse'][p[1]])
    _require(_exact(row['peak'], peak), 'Peak identity mismatch')
    _keys(row['wrong'], WIDTH)
    for task, errors in row['wrong'].items():
        _require(type(errors) is list and len(errors) == 32 and
                 sum(_count(n, 64) for n in errors) == groups[task]['wrong_validity'],
                 'Slot validity mismatch')
    _keys(row['by_label'], ('early', 'late'))
    for task, labels in row['by_label'].items():
        _keys(labels, [f'l{i}' for i in range(8)])
        total = weighted = 0
        for label, item in labels.items():
            _keys(item, ('n', 'mse'))
            n = _count(item['n'], 64)
            total += n
            _require(denominators.setdefault((slot, task, label), n) == n, 'Label denominator drift')
            if n:
                weighted += n * _measurement(item['mse'])
            else:
                _require(item['mse'] is None, 'Nonempty missing label')
        # Two different FP32 reduction orders for the same 64 nonnegative errors.
        _require(total == 64 and math.isclose(weighted/64, groups[task]['mse'][slot],
                                              rel_tol=1e-5, abs_tol=1e-37), 'Label MSE mismatch')


def _history(job, history, denominators):
    arm = job['arm']
    checks = design.checks(arm)
    _require(type(history) is list and len(history) == len(checks), 'Incomplete history')
    elapsed = 0
    for step, row in zip(checks, history):
        _keys(row, ('step', 'updates', 'local', 'peak', 'wrong', 'by_label', 'train_loss',
                    'grad_norm', 'lr', 'elapsed'))
        _require(_exact(row['step'], step) and _exact(row['updates'], step-checks[0]), 'History cadence')
        _require(_measurement(row['elapsed']) >= elapsed, 'Elapsed time regression')
        elapsed = row['elapsed']
        if step == checks[0]:
            _require(all(row[k] is None for k in ('lr', 'train_loss', 'grad_norm')), 'Origin interval')
        else:
            _require(_exact(row['lr'], design.rate(arm, step)), 'LR mismatch')
            _measurement(row['train_loss'])
            _measurement(row['grad_norm'])
        _local(row['local'], 64)
        _diagnostics(row, job['diagnostic_slot'], denominators)


def _trajectory(rows, previous=None):
    """Transitions are (previous observation, current observation], never exact times."""
    first = sustained = confirmed = None
    crossings, relapses = [], []
    streak = 0
    for i, row in enumerate(rows):
        step, passed = row['step'], row['local']['certified']
        if previous is not None and previous['local']['certified'] != passed:
            (crossings if passed else relapses).append([previous['step'], step])
        if passed and first is None:
            first = step
        streak = streak + 1 if passed else 0
        if streak == 3 and sustained is None:
            sustained, confirmed = rows[i-2]['step'], step
        previous = row
    return dict(first_pass=first, first_sustained=sustained, confirmed_at=confirmed,
                crossings=crossings, relapses=relapses, right_censored=first is None,
                through=rows[-1]['step'], terminal=rows[-1]['local']['certified'])


def reduce(originals, results):
    plan = design.plan()
    original_passes, unchanged = _originals(originals, e14g_design.plan())
    _require(type(results) is list and len(results) == len(plan['jobs']) == 15, 'Incomplete 14H')
    incumbents, denominators, runs = {}, {}, []
    outcomes = {a: {} for a in design.ARMS}
    for job, result in zip(plan['jobs'], results):
        _keys(result, ('job', 'audit', 'history'))
        _require(_exact(job, result['job']), 'Unexpected 14H job or order')
        history = result['history']
        _history(job, history, denominators)
        # G2's full-encoder audit mode expects isolation=None. Preserve the real job in output.
        run = _run(dict(job, arm='continue-all'), result['audit'], history[-1]['local'], incumbents)
        prefix = [r for r in history if r['step'] < 0]
        run.update(job=job, history=history, early_prefix=_trajectory(prefix) if prefix else None,
                   trajectory=_trajectory(history[len(prefix):], prefix[-1] if prefix else None))
        runs.append(run)
        outcomes[job['arm']][job['input']] = run['passed']
    decision = design.decision(outcomes)
    updates = sum(r['history'][-1]['updates'] for r in runs)
    counts = dict(fits=len(runs), updates=updates, presentations=64*updates,
                  checkpoints=sum(len(r['job']['saves']) for r in runs),
                  screens=sum(len(r['history']) for r in runs), integration_cells=8*len(runs))
    _require(counts == plan['totals'], 'Design totals mismatch')
    counts.update(originals=len(originals), original_passes=sum(original_passes.values()),
                  unchanged_passes=sum(unchanged.values()), fit_passes=sum(decision['passes'].values()))
    return dict(results=runs, original_passes=original_passes, unchanged=unchanged, counts=counts,
                arm_passes=decision['passes'], outcomes=outcomes,
                candidate=decision['candidate'] if all(unchanged.values()) else None)
