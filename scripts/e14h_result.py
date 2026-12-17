"""14H fit/audit contract. Reconstruct ordered exposure without training examples."""
from functools import lru_cache
import hashlib
import json
import math
import time

from scripts import e14_data, e14_lock, e14_refit, e14h_design as design
from scripts.e14_lock import digest
from scripts.e14f_identity import gate, require, same, sha

PLAN = 'd15e78be940118256fcb3acf0080506dbbf05d4b9429b96b8c1cae9a971b7e83'
JOBS = design.plan()['jobs']
SOURCES = {j['input']:j for j in JOBS[::5]}
ORDER = [(j,n) for j in JOBS for n in j['saves']]
TERMINALS = [i for i,(_,n) in enumerate(ORDER) if n == design.EXTENSION]


def check_manifest(m):
    require(m['study'] == '14H' and m['plan'] == digest(design.plan()) == PLAN
            and m['pools'] == e14_lock.POOLS and m['software'] == e14_lock.SOFTWARE
            and m['deadline'] == m['start']+5400 and set(m['sources']) == set(SOURCES), 'Study drift')
    for b in m['sources'].values():
        for k in ('source_file','early_file','parent_file','source_sha','early_sha','parent_sha','anchor_sha'):
            sha(b[k])
        require(not gate(b['screen']), 'Ineligible source')
    for k in ('train','validation','inputs','archive','g1'):
        sha(m[k])


def clock(m,reserve=210):
    now = time.time()
    require(m['start'] <= now < m['deadline']-reserve,'Outside 14H budget')
    return now


def identity(m,job):
    return dict(manifest=digest(m), job=job)


def check_origin(b, info):
    for k,src in [('component_sha','source_sha'),('early_component_sha','early_sha'),
                  ('anchor_sha','anchor_sha'),('parent_sha','parent_sha')]:
        require(info[k] == b[src], 'Original weights changed')
    old, new = b['screen'], info['local']
    require(not gate(new) and old['wrong_validity'] == new['wrong_validity'], 'Terminal certificate drift')
    for task,group in old['groups'].items():
        now = new['groups'][task]
        require(now['wrong_validity'] == group['wrong_validity'] and now['valid'] == group['valid'], 'Validity drift')
        for x,y in zip(group['mse']+[group['loss']],now['mse']+[now['loss']],strict=True):
            require(math.isclose(x,y,abs_tol=2e-6,rel_tol=2e-4),'Cross-device screen drift')


def stream_sha(stream):
    state = stream.state_dict()
    for field in ('lengths','remaining','epochs'):
        state[field] = {':'.join(k):v for k,v in state[field].items()}
    return digest(state)


@lru_cache(None)
def decks(key):
    job = SOURCES[key]
    class Inspect(e14_refit._Replay):
        def _draw(self,pair):
            ids = super()._draw(pair)
            require(len(ids) == len(set(ids)) == 8 and pair[0] == job['language'],'Invalid matched exposure')
            current.append(ids)
            return ids
    empty = {s:{g:[()]*n for g,n in e14_data.TRAIN.items()} for s in ('en','es')}
    stream = Inspect(empty,dict(job,role='encoder',size=64,start=2500),dict(sampler_seed=job['routes']))
    h = hashlib.sha256()
    count = 0
    result = {}
    while stream.step < 35956:
        current = []
        if stream.next() is not None:
            count += 1
            require(len(current) == 4,'Wrong batch')
            if stream.step > 19228:
                h.update((json.dumps([job['language'],current],separators=(',',':'))+'\n').encode())
        if stream.step in (19228,27592,35956):
            require(2*count == stream.step-2500,'Unbalanced replay')
            result[count-8364] = (h.hexdigest(), stream_sha(stream))
    return result


def publication(m,pubs,i):
    job,n = ORDER[i]
    row = pubs[i]
    meta = row['metadata']
    same(meta['identity'],identity(m,job),'Wrong checkpoint identity')
    b = m['sources'][job['input']]
    require(meta['source_sha'] == b['early_sha' if job['origin']==14000 else 'source_sha'] and
            meta['anchor_sha'] == b['anchor_sha'] and meta['step'] == n and
            (meta['batch_sha'],meta['stream_sha']) == decks(job['input'])[n], 'Source, sampler or batch drift')
    sha(row['sha']); sha(meta['component_sha'])
    history = meta['history']
    same([v['step'] for v in history],[s for s in design.checks(job['arm']) if s<=n],'Measurement cadence')
    for v in history:
        gate(v['local'])
    if n != job['saves'][0]:
        previous = pubs[i-1]['metadata']['history']
        same(history[:len(previous)], previous, 'History changed')
    if job['origin']==19228:
        same(history[0]['local'],pubs[11*list(SOURCES).index(job['input'])]['metadata']['history'][0]['local'],
             'Initial S differs across arms')
    require((pubs[i-1]['verified'] if i else m['start']) < row['verified'] < m['deadline']-210,'Publication time')


def seal(m,pubs,drill,preflight,when):
    check_manifest(m)
    require(len(pubs) == len(set(p['sha'] for p in pubs)) == len(ORDER) == 33, 'Missing or repeated save')
    for i in range(len(pubs)):
        publication(m,pubs,i)
    require(preflight['device']=='cuda' and set(preflight['arms'])=={'keep-hold','fresh-hold'} and
            all(a['resume'] is True and a['bitwise'] is True for a in preflight['arms'].values()) and
            set(preflight['origins']) == set(SOURCES),'Missing preflight')
    for key,info in preflight['origins'].items():
        check_origin(m['sources'][key],info)
        first = pubs[11*list(SOURCES).index(key)]['metadata']['history'][0]['local']
        same(first,info['local'],'Unreproduced initial S')
    require(m['start'] <= preflight['time'] < pubs[0]['verified'] < drill['time'] < pubs[1]['verified']
            and pubs[-1]['verified'] <= when < m['deadline']-210, 'Seal order')
    same(drill,dict(sha=pubs[0]['sha'],metadata=digest(pubs[0]['metadata']),time=drill['time']),'Cold restore')
    return dict(manifest=digest(m),ledger=digest(pubs),preflight=digest(preflight),drill=digest(drill),time=when)


def verify(m,fitted,rows,g1):
    from scripts.e14h_decision import reduce
    pubs = fitted['pubs']
    frozen = fitted['seal']
    same(frozen,seal(m,pubs,fitted['drill'],fitted['preflight'],frozen['time']),'Broken seal')
    require(digest(g1)==m['g1'] and g1['eligible'] is True and len(rows)==15,'Original decision or missing audits')
    last = frozen['time']
    results = []
    for job,i,row in zip(JOBS,TERMINALS,rows,strict=True):
        p = pubs[i]
        require(row['key']==job['key'] and row['sha']==p['sha'] and row['seal']==digest(frozen) and
                last < row['time'] < m['deadline']-210, 'Out of order or wrong audit')
        last = row['time']
        a = row['audit']
        for field in ('parent_sha','anchor_sha','source_sha','component_sha'):
            ref = m['sources'][job['input']] if field=='parent_sha' else p['metadata']
            require(a[field]==ref[field],'Audit module mismatch')
        results.append(dict(job=job,audit=a,history=p['metadata']['history']))
    return reduce(g1['summary'],results)
