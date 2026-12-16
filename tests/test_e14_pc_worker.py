import random
import time
from types import SimpleNamespace

import pytest

import scripts
from scripts import e14_confirmation as confirmation, e14_plan as plan, e14_worker as worker, role_data


@pytest.fixture
def locked(monkeypatch):
    jobs = confirmation.trials(16, 5, dict.fromkeys(plan.ARMS, 1))
    start = int(time.time()) - 10
    base = dict(phase='PC', start=start, deadline=start + 129600, revision='locked')

    def check_base(candidate):
        if candidate != base:
            raise ValueError('Base drift')

    lock = SimpleNamespace(jobs=lambda: iter(jobs), check_base=check_base)
    monkeypatch.setattr(scripts, 'e14_lock', lock, raising=False)
    return base, jobs


def test_locked_schedule_and_guards(locked):
    base, jobs = locked
    for offset in range(0, 60, 6):
        group = jobs[offset:offset+6]
        checks = confirmation.checks(group)
        for t in group:
            assert worker.pc_schedule(dict(base=base, trial=t)) == (group[0], checks[t['arm']])
    req = dict(base=base, trial=jobs[0])
    for trial in (plan.job(64, 14900, 0, 'M+'), plan.job(16, 14300, 0, 'prefix'),
                  dict(jobs[0], config=False), dict(jobs[0], end=5), dict(jobs[0], extra=True)):
        with pytest.raises(ValueError, match='Trial drift'):
            worker.pc_schedule(dict(req, trial=trial))
    for change in (dict(profile=True), dict(drill=True), dict(base=dict(base, revision='new')),
                   dict(base=dict(base, deadline=base['deadline']+1)),
                   dict(base=dict(base, start=base['start']+100, deadline=base['deadline']+100))):
        with pytest.raises(ValueError):
            worker.pc_schedule(dict(req, **change))
    with pytest.raises(ValueError, match='Missing parent'):
        worker.run(dict(req, trial=jobs[1]), {}, 'cpu', None)


def test_paired_initial_parameters():
    hashes = {a: worker.shared_hashes(worker.api(a).build(a, 14000, 'cpu'))
              for a in confirmation.STAGES}
    assert set(hashes['prefix']) == {'core'}
    assert len({hashes[a]['core'] for a in ('prefix', 'S', 'J', 'J0')}) == 1
    assert len({hashes[a]['text'] for a in ('S', 'J', 'J0')}) == 1
    assert hashes['M'] == hashes['M+'] and set(hashes['M']) == {'lm'}
    for arm in ('J', 'M'):
        other = worker.shared_hashes(worker.api(arm).build(arm, 14001, 'cpu'))
        assert all(len(value) == 64 and value != other[k] for k, value in hashes[arm].items())


def test_pc_fork_verified_resume_and_retention(locked, monkeypatch, tmp_path):
    base, jobs = locked
    # Short synthetic P geometry; retain real schedules, optimizer, RNG and sampler replay.
    for t in jobs[:6]:
        t.update(start=4 if t['start'] else 0, end=4 if t['arm'] == 'prefix' else 8)
    prefix, child = jobs[:2]
    rng = random.Random(98)
    pools = {lang: {g: [role_data.sample(rng, g, False) for _ in range(10)]
                    for g in role_data.GROUPS[:4]} for lang in ('en', 'es')}
    pools['validation'] = object()
    events, saved = [], {}

    def evaluate(model, rows, *, parity):
        assert rows is pools['validation'] and not parity
        return dict(loss=1., paired=0, all_four=0)

    def publish(path, sha, identity, history, initial):
        assert worker.digest(path) == sha
        assert all(h['train_peak_bytes'] == 0 and h['train_seconds'] > 0 for h in history)
        step = identity['step']
        saved[step] = dict(sha=sha, identity=identity, initial=initial, fork=False)
        if step == 5:
            (tmp_path / (sha + '.pt')).write_bytes(path.read_bytes())

    monkeypatch.setattr(worker.e14_metrics, 'evaluate', evaluate)
    monkeypatch.setattr(worker, 'publish', publish)
    monkeypatch.setattr(worker, 'emit', lambda event, **row: events.append((event, row)))
    worker.run(dict(base=base, trial=prefix), pools, 'cpu', tmp_path)
    shared = events[0][1]['shared']
    parent = dict(saved[4], fork=True)
    req = dict(base=base, trial=child, incoming=parent)
    for wrong in (jobs[6], jobs[12]):
        other = dict(parent, identity=dict(parent['identity'], trial=wrong))
        with pytest.raises(ValueError, match='parent'):
            worker.run(dict(req, incoming=other), pools, 'cpu', tmp_path)
    events.clear()
    worker.run(req, pools, 'cpu', tmp_path)
    ready, done = events[0][1], events[-1]
    assert ready['step'] == 4 and ready['shared']['core'] == shared['core']
    assert done[0] == 'done' and done[1]['initial'] == ready['initial']
    assert {p.name for p in tmp_path.iterdir()} == {saved[i]['sha'] + '.pt' for i in (4, 5, 8)}
    events.clear()
    worker.run(dict(req, incoming=saved[5]), pools, 'cpu', tmp_path)
    assert events[0] == ('ready', dict(ready, step=5)) and events[-1] == done
    (tmp_path / (saved[5]['sha'] + '.pt')).write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='SHA-256'):
        worker.run(dict(req, incoming=saved[5]), pools, 'cpu', tmp_path)
