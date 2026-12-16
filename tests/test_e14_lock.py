from copy import deepcopy

import pytest

from scripts import e14_lock as lock


def fixture(d=True):
    base = dict(phase='PC', start=lock.START, deadline=lock.DEADLINE, env=lock.ENV,
                software=lock.SOFTWARE, pools=lock.POOLS, archive='3'*64, revision='1'*40)
    rows = {t['key']: dict(identity=dict(base=base, trial=t, step=t['end']), sha=lock.digest(t))
            for t in lock.jobs() + (lock.refits() if d else [])}
    return base, rows


def test_exclusive(tmp_path):
    base, rows = fixture()
    record = lock.seal(base, rows, True)
    assert len(rows) == 80
    parent = lock.refits()[0]['parent_key']
    for scope in ('main', 'replacement'):
        lock.claim(tmp_path, record, parent, scope)
        with pytest.raises(FileExistsError):
            lock.claim(tmp_path, record, parent, scope)
    with pytest.raises(ValueError):
        lock.claim(tmp_path, record, lock.jobs()[0]['key'], 'main')
    base, rows = fixture(False)
    with pytest.raises(ValueError):
        lock.claim(tmp_path, lock.seal(base, rows, False), parent, 'replacement')


def test_wrong_boundaries():
    base, rows = fixture()
    for field in base:
        with pytest.raises(ValueError):
            lock.check_base({**base, field: ''})
    first, second = list(rows)[:2]
    for change in ('partial', 'duplicate', 'step', 'recipe'):
        bad = deepcopy(rows)
        if change == 'partial':
            del bad[first]
        elif change == 'duplicate':
            bad[first]['sha'] = bad[second]['sha']
        elif change == 'step':
            bad[first]['identity']['step'] -= 1
        else:
            bad[first]['identity']['trial']['recipe'][0] = 0
        with pytest.raises(ValueError):
            lock.seal(base, bad, True)
