"""14G G2: fit ledger, external restore witness and post-seal evidence checks."""
import hashlib
import json
import time
from functools import lru_cache

from scripts import e14g_design as design, e14_stream, e14_lock
from scripts.e14_lock import digest
from scripts.e14f_identity import require, same, sha, gate
from scripts.e14g_diagnostic import PLAN

JOBS = design.plan()['jobs']
TARGETS = {k:i for _, a, b, i in design.CASES for k in (a,b)}
SOURCES = {r['key']:r for r in design.roster() if r['key'] in TARGETS}


def check_manifest(m):
    require(digest(design.plan()) == m['plan'] == PLAN and m['pools'] == e14_lock.POOLS and
            m['software'] == e14_lock.SOFTWARE and m['deadline'] == m['start']+3600 and
            m['study'] == '14G-G2' and set(m['sources']) == set(SOURCES), 'Manifest drift')
    for key, row in m['sources'].items():
        require(row['slot'] == TARGETS[key], 'Routing drift')
        for k in ('parent_sha','source_sha','anchor_sha','parent_file','source_file'):
            sha(row[k])
    for field in ('train','validation','g1','inputs','archive'):
        sha(m[field])


def clock(m, reserve=210):
    now = time.time()
    require(m['start'] <= now < m['deadline']-reserve, 'Outside 14G budget')
    return now


def identity(m, job):
    return dict(manifest=digest(m), job=job, binding=m['sources'][job['input']])


@lru_cache(None)
def decks(seed, lang):
    # Reconstruct the draws from the locked pool lengths, not the fit's saved stream.
    dims = dict(one=512, early=20000, late=20000, variables=2048)
    stream = e14_stream.Stream({s:{k:range(n) for k,n in dims.items()} for s in ('en','es')}, seed, 64)
    h = hashlib.sha256()
    result = {}
    for step in range(1,1025):
        ids = [stream._draw((lang, task)) for task in ('one','early','late','variables')]
        require(all(len(set(x)) == len(x) == 8 for x in ids), 'Deck cardinality')
        h.update((json.dumps([lang,ids],separators=(',',':'))+'\n').encode())
        if step in (512,1024):
            result[step] = h.hexdigest()
    return result


def publication(m, pubs, i):
    row = pubs[i]
    job, step = JOBS[i//2], (512,1024)[i%2]
    meta = row['metadata']
    same(meta['identity'], identity(m,job), 'Wrong checkpoint identity')
    binding = m['sources'][job['input']]
    require(meta['source_sha'] == binding['source_sha'] and meta['anchor_sha'] == binding['anchor_sha'] and
            meta['step'] == step and meta['batch_sha'] == decks(job['deck'], SOURCES[job['input']]['language'])[step],
            'Checkpoint or deck mismatch')
    sha(row['sha']); sha(meta['component_sha'])
    history = meta['history']
    same([v['step'] for v in history], [k for k in (0,64,256,512,1024) if k <= step], 'Check cadence')
    for v in history:
        gate(v['local'])  # A finite certificate miss is data, never an early exit.
    if i%2:
        same(history[:-1],pubs[i-1]['metadata']['history'],'History changed across saves')
    if job['arm'] == 'continue-all':
        same(history[0],pubs[i-4]['metadata']['history'][0], 'Original S differs across arms')
    require((pubs[i-1]['verified'] if i else m['start']) < row['verified'] < m['deadline']-210,
            'Invalid checkpoint time')


def seal(m, pubs, drill, preflight, when):
    check_manifest(m)
    require(len(pubs) == len(set(p['sha'] for p in pubs)) == 36, 'Incomplete or duplicated saves')
    for i in range(36):
        publication(m,pubs,i)
    require(set(preflight['arms']) == {'continue-row','reset-row','continue-all'} and
            preflight['device'] == 'cuda' and all(x['resume'] is True and x['rollback'] is True
            for x in preflight['arms'].values()), 'Missing device preflight')
    require(m['start'] <= preflight['time'] < pubs[0]['verified'] < drill['time'] < pubs[1]['verified']
            and pubs[-1]['verified'] <= when < m['deadline']-210, 'Event order')
    same(drill,dict(sha=pubs[0]['sha'],metadata=digest(pubs[0]['metadata']),time=drill['time']), 'Cold restore')
    return dict(manifest=digest(m), ledger=digest(pubs), drill=digest(drill), preflight=digest(preflight), time=when)


def verify(m, fitted, rows, g1):
    from scripts.e14g_decision import reduce
    pubs = fitted['pubs']
    frozen = fitted['seal']
    same(frozen,seal(m,pubs,fitted['drill'],fitted['preflight'],frozen['time']), 'Broken seal')
    require(digest(g1) == m['g1'] and g1['eligible'] is True and len(rows) == 18, 'Incomplete study')
    results = []
    last = frozen['time']
    for index, (job,row) in enumerate(zip(JOBS,rows,strict=True)):
        terminal = pubs[2*index+1]
        a = row['audit']
        require(row['key'] == job['key'] and row['seal'] == digest(frozen) and row['sha'] == terminal['sha']
                and last < row['time'] < m['deadline']-210, 'Out-of-order or unbound audit')
        last = row['time']
        for k in ('source_sha','anchor_sha','component_sha','parent_sha'):
            expected = (m['sources'][job['input']] if k == 'parent_sha' else terminal['metadata'])[k]
            require(a[k] == expected, 'Audit module mismatch')
        results.append(dict(job=job,audit=a,terminal=terminal['metadata']['history'][-1]['local']))
    return reduce(g1['summary'],results)
