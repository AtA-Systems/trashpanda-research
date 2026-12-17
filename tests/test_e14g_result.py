"""Cold-restore, publication and fit/audit order contract, without model inference."""
import pytest
from test_e14g_decision import evidence
from scripts import e14g_result as r


def test_full_ledger(evidence):
    originals,results = evidence
    g1 = dict(eligible=True,summary=originals)
    sources = {k:dict(slot=i,source_file='1'*64,parent_file='2'*64,parent_sha='a'*64,
                      source_sha='b'*64,anchor_sha='d'*64) for k,i in r.TARGETS.items()}
    m = dict(study='14G-G2',plan=r.PLAN,pools=r.e14_lock.POOLS,software=r.e14_lock.SOFTWARE,
             start=0,deadline=3600,train='0'*64,validation='2'*64,inputs='3'*64,archive='4'*64,
             sources=sources,g1=r.digest(g1))
    pubs=[]
    rows=[]
    for i,result in enumerate(results):
        job = result['job']
        for n in (512,1024):
            meta = dict(identity=r.identity(m,job),step=n,anchor_sha='d'*64,source_sha='b'*64,
                        component_sha='c'*64,history=[dict(step=k,local=result['terminal'])
                        for k in (0,64,256,512,1024) if k<=n],batch_sha=r.decks(job['deck'],
                        r.SOURCES[job['input']]['language'])[n])
            pubs.append(dict(sha=r.digest([job,n]),verified=10+len(pubs)*5,metadata=meta))
        rows.append(dict(key=job['key'],sha=pubs[-1]['sha'],time=300+i,audit=result['audit']))
    pre = dict(time=1,device='cuda',arms={a:dict(resume=True,rollback=True) for a in r.design.ARMS})
    drill = dict(sha=pubs[0]['sha'],metadata=r.digest(pubs[0]['metadata']),time=12)
    seal = r.seal(m,pubs,drill,pre,200)
    fitted = dict(seal=seal,pubs=pubs,drill=drill,preflight=pre)
    for row in rows:
        row['seal'] = r.digest(seal)
    assert r.verify(m,fitted,rows,g1)['nomination'] == 'continue-row'
    for obj,field,wrong in [(rows[0],'time',199),(rows[-1],'sha',rows[0]['sha']),
                            (drill,'time',20),(pre['arms']['reset-row'],'rollback',False),
                            (pubs[0]['metadata'],'batch_sha','0'*64),(rows[1]['audit'],'source_sha','1'*64),
                            (pubs[4],'verified',0),(m,'deadline',3601)]:
        old = obj[field]
        obj[field] = wrong
        with pytest.raises(ValueError):
            r.verify(m,fitted,rows,g1)
        obj[field] = old
