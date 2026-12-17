import collections
import torch
from scripts import e14e_plan as plan, e14e_sweep as sweep


def test_plan():
    jobs = plan.trials()
    assert len(jobs) == len({t['key'] for t in jobs}) == 156
    fresh = [t for t in jobs if t['cohort']=='fresh']
    assert collections.Counter(t['arm'] for t in fresh) == dict.fromkeys(plan.ARMS, 30)
    for n in range(16000, 16030):
        rows = [t for t in fresh if t['seed'] == n]
        assert {t['arm'] for t in rows} == set(plan.ARMS)
        assert len({(t['parent_key'],t['language']) for t in rows}) == 1
    assert not any(t['arm']=='baseline' and t['seed']<16000 for t in jobs)


def test_schedule_and_gate():
    parent = next(p for p in plan.lock.jobs() if p['key']==plan.trials()[0]['parent_key'])
    assert plan.rate(parent,'stable',2501)==plan.rate(parent,'baseline',2501)
    assert plan.rate(parent,'stable',10864)==.0003 > plan.rate(parent,'baseline',10864)
    assert plan.rate(parent,'stable',19228)==0
    row = dict(loss=.0002, max_slot_mse=.004, wrong_validity=0)
    assert plan.certified(row)
    for k,v in [('loss',.001),('max_slot_mse',.005),('wrong_validity',1)]:
        assert not plan.certified({**row,k:v})


def test_mask_and_penalty():
    x = torch.tensor([[[2.],[1.],[90.]],[[0.],[5.],[2.]]], requires_grad=True)
    valid = torch.tensor([[True,True,False],[True,False,False]])
    y = torch.zeros_like(x)
    plain,_ = sweep.slot_loss(x,y,valid)
    penalty,_ = sweep.slot_loss(x,y,valid,True)
    assert plain.item() == 1.25 and penalty.item()==3.25
    penalty.backward()
    assert not x.grad[~valid].count_nonzero()


def test_depth_and_width():
    jobs=plan.trials()
    pool = {l:{g:[None]*16 for g in sweep.e14_metrics.GROUPS} for l in ('en','es')}
    parent=next(p for p in plan.lock.jobs() if p['key']==jobs[0]['parent_key'])
    for arm in plan.ARMS:
        t=next(r for r in jobs if r['seed']==16000 and r['arm']==arm)
        enc,_,_=sweep.make(t,parent,pool,'cpu')
        assert enc.embedding.embedding_dim==(128 if arm=='narrow' else 256)
        slots,logits=enc(torch.ones((2,32),dtype=torch.long))
        assert slots.values.shape==(2,32,256) and logits.shape==(2,32)
