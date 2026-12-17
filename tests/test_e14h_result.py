"""Complete synthetic ledger and adversarial evidence checks, no model inputs."""
from copy import deepcopy
import pytest
from scripts import e14h_result as r, e14h_fit as fit
from tests.test_e14h_decision import study, evidence, miss


def test_full_replay(study):
    originals,results = study
    g1 = dict(eligible=True,summary=originals)
    sources,origins = {},{}
    for key in r.SOURCES:
        screen = deepcopy(results[0]['history'][0]['local'])
        miss(screen)
        sources[key] = dict(parent_file='1'*64,source_file='2'*64,early_file='3'*64,source_sha='b'*64,
                            early_sha='e'*64,parent_sha='a'*64,anchor_sha='d'*64,screen=screen)
        origins[key] = dict(local=screen,component_sha='b'*64,early_component_sha='e'*64,
                            anchor_sha='d'*64,parent_sha='a'*64)
    m = dict(study='14H',plan=r.PLAN,software=r.e14_lock.SOFTWARE,pools=r.e14_lock.POOLS,
             start=0,deadline=5400,inputs='4'*64,archive='5'*64,train='6'*64,validation='7'*64,
             sources=sources,g1=r.digest(g1))
    pre = dict(device='cuda',time=1,arms={a:dict(bitwise=True,resume=True) for a in ('keep-hold','fresh-hold')},
               origins=origins)
    pubs,rows = [],[]
    for index,x in enumerate(results):
        job = x['job']
        miss(x['history'][0]['local'])
        if job['origin'] == 14000:
            x['audit']['source_sha'] = 'e'*64
        for n in job['saves']:
            batch,stream = r.decks(job['input'])[n]
            meta = dict(identity=r.identity(m,job),step=n,history=[h for h in x['history'] if h['step']<=n],
                        component_sha='c'*64,source_sha=x['audit']['source_sha'],anchor_sha='d'*64,
                        batch_sha=batch,stream_sha=stream)
            pubs.append(dict(sha=r.digest([job,n]),verified=10+5*len(pubs),metadata=meta))
        rows.append(dict(key=job['key'],sha=pubs[-1]['sha'],time=300+index,audit=x['audit']))
    drill = dict(sha=pubs[0]['sha'],metadata=r.digest(pubs[0]['metadata']),time=12)
    seal = r.seal(m,pubs,drill,pre,200)
    fitted = dict(seal=seal,pubs=pubs,drill=drill,preflight=pre)
    for row in rows:
        row['seal'] = r.digest(seal)
    assert r.verify(m,fitted,rows,g1)['candidate']=='keep-hold'
    for obj,k,bad in [(pubs[8]['metadata'],'step',1),(pubs[0]['metadata'],'batch_sha','e'*64),
                      (pubs[1]['metadata'],'stream_sha','d'*64),(drill,'time',35),
                      (rows[-1],'time',150),(rows[1]['audit'],'anchor_sha','a'*64),
                      (rows[4],'sha',rows[0]['sha']),(m,'deadline',5401)]:
        old = obj[k]
        obj[k] = bad
        with pytest.raises(ValueError):
            r.verify(m,fitted,rows,g1)
        obj[k] = old


def test_independent_index_matches_fit():
    pools = {s:{g:range(n) for g,n in r.e14_data.TRAIN.items()} for s in ('en','es')}
    for key,job in r.SOURCES.items():
        replay = fit._Deck(job,pools,2500)
        for n,(h,stream) in r.decks(key).items():
            while replay.control.step < 19228+2*n:
                replay.tick()
            assert (replay.digest.hexdigest(),fit.stream_sha(replay.control.state_dict())) == (h,stream)
