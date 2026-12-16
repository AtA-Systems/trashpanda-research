import random
import time

import pytest

from scripts import e14_worker as worker, e14_plan as plan, role_data


def test_drill(tmp_path, monkeypatch):
    rng = random.Random(98)
    pools = {lang:{g:[role_data.sample(rng, g, False) for _ in range(10)]
                   for g in role_data.GROUPS[:4]} for lang in ('en','es')}
    events, saved = [], {}
    monkeypatch.setattr(worker, 'emit', lambda kind,**row:events.append((kind,row)))

    def publish(path, sha, identity, history, initial):
        (tmp_path/(sha+'.pt')).write_bytes(path.read_bytes())
        saved.update(sha=sha, identity=identity, initial=initial, fork=False)

    monkeypatch.setattr(worker,'publish',publish)
    req = dict(base=dict(deadline=int(time.time()+600)),trial=plan.job(64,14900,0,'M+'))
    worker.run(req, pools, 'cpu',tmp_path)
    assert saved['identity']['step'] == 4 and events[-1][0] == 'done'
    worker.run(dict(req,incoming=saved), pools, 'cpu',tmp_path)
    assert events[-1] == events[-3]
    req['base'] = dict(deadline=0)
    with pytest.raises(ValueError, match='deadline'):
        worker.run(dict(req,incoming=saved), pools, 'cpu',tmp_path)


@pytest.mark.parametrize('size',[16,64])
def test_tuning_contract(size):
    costs = worker.verify()['blocks']
    trials = list(plan.jobs(size))
    assert len(trials)==32 and len({t['key'] for t in trials})==32
    for t in trials:
        checks, saves = plan.checks(t)
        assert checks[-1] == max(saves) == t['end'] and min(checks)>t['start']
        assert plan.rate(t,t['end'])==0 and plan.rate(t,t['start']+1)>0
        assert t['end']%4==0
        if t['arm']!='prefix':
            charge = (costs[t['arm']]*(t['end']-t['start'])+costs['prefix']*t['start'])*size//64
            assert .99*plan.COST['cap']<=charge<=plan.COST['cap']
            assert charge+costs[t['arm']]*size//16 > plan.COST['cap']
    scores = {t['key']:dict(paired=512,all_four=500) for t in trials}
    scores[plan.job(size,14301,2,'S')['key']]['all_four'] += 1
    selected = plan.select(size,scores)
    assert selected['S']['index']==2 and selected['J']['index']==0
    with pytest.raises(KeyError):
        plan.select(size,{})


def test_quality_gate_is_common():
    rows = {t['key']:dict(paired=990,all_four=950) for size in (16,64) for t in plan.jobs(size,True)}
    assert plan.batch_choice(rows)['size']==64
    rows[plan.job(64,plan.QUALITY,0,'M+')['key']]['paired'] -= 31
    assert plan.batch_choice(rows)['size']==16
