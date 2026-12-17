"""Portable 14G repair execution. Storage and resource ownership belong to the caller."""
import gzip
from dataclasses import replace

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from scripts import e14_lock, e14f_design, e14g_diagnostic as d, e14g_result as r, e14g_fit as fit
from scripts.e14f_identity import require, same, check_slice
from scripts.e14_lock import digest
from trashpanda.cognition.training import weight_hash
from trashpanda.provenance.core import parse_json, sha256_file


def data(root,m,audit=False):
    name = 'validation' if audit else 'train'
    path = root/(name+'.gz')
    require(sha256_file(path) == m[name], 'Data drift')
    pools = parse_json(gzip.decompress(path.read_bytes()))
    check_slice(pools)
    require(set(pools) == ({'validation'} if audit else {'en','es','validation'}) and
            all(len(v) == (128 if audit else 32) for v in pools['validation'].values()), 'Split drift')
    return pools


def models(root,m,key,device):
    inputs = root/'inputs'
    manifest = parse_json((inputs/'manifest.json').read_bytes())
    require(digest(manifest) == m['inputs'], 'Input manifest drift')
    jobs = {j['key']:j for j in e14_lock.jobs()+e14_lock.refits()+e14f_design.design()['jobs']}
    s = r.SOURCES[key]
    b = m['sources'][key]
    require(manifest[key]['sha'] == b['source_file'] and manifest[s['parent']]['sha'] == b['parent_file'],
            'Source file drift')
    parent = d.load(inputs,manifest,jobs[s['parent']]).to(device)
    parent.config = replace(parent.config, device=torch.device(device).type)
    source = d.load(inputs,manifest,jobs[key]).to(device)
    intact(parent,source,b)
    return parent,source,s['language'],b['slot']


def intact(parent,source,b):
    require(weight_hash(parent) == b['parent_sha'] and weight_hash(parent.anchor) == b['anchor_sha']
            and weight_hash(source) == b['source_sha'], 'Partner or source drift')


class ColdRestore(Exception):
    """Planned stop at first publication; never train past it in this process."""


def run(root, m, request, emit, device='cuda'):
    r.check_manifest(m)
    r.clock(m)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    with sdpa_kernel(SDPBackend.MATH):
        return _execute(root,m,request,emit,device)


def _execute(root,m,request,emit,device):
    state = root/'state'
    op = request['op']
    if op == 'audit':
        from scripts.e14g_audit import evaluate
        fitted = request['fitted']
        frozen = fitted['seal']
        pubs = fitted['pubs']
        same(r.seal(m,pubs,fitted['drill'],fitted['preflight'],frozen['time']), frozen, 'Fit seal')
        pools = data(root,m,True)
        for i,job in enumerate(r.JOBS):
            r.clock(m)
            parent,source,lang,slot = models(root,m,job['input'],device)
            terminal = pubs[2*i+1]
            h = terminal['sha']
            component,meta = fit.load(job,r.identity(m,job),source,slot,state/(h+'.pt'),h)
            same(meta,terminal['metadata'],'Terminal load mismatch')
            a = evaluate(parent,source,component,lang,slot,pools,job['arm'] != 'continue-all')
            emit('audit',dict(key=job['key'],seal=digest(frozen),sha=h,audit=a))
        return 'audited'

    require(op in ('pilot','resume') and not (root/'validation.gz').exists(), 'No training after seal')
    pools = data(root,m)
    if op == 'pilot':
        require(not state.exists(),'Prior state')
        emit('preflight',fit.preflight(device,root/'synthetic'))
    else:
        first = request['first']
        r.publication(m,[first],0)
    for i,job in enumerate(r.JOBS):
        r.clock(m,540)
        parent,source,lang,slot = models(root,m,job['input'],device)
        ident = r.identity(m,job)
        resume = None
        if i == 0 and op == 'resume':
            resume = (root/'restored.pt',first['sha'])
            _,meta = fit.load(job,ident,source,slot,*resume)
            same(meta,first['metadata'],'Cold restore metadata')
            emit('drill',dict(sha=first['sha'],metadata=digest(meta)))

        def publish(path,h,metadata):
            intact(parent,source,ident['binding'])
            r.clock(m,540)
            emit('save',dict(sha=h,metadata=metadata),path)
            if op == 'pilot':
                raise ColdRestore()

        def stop():
            r.clock(m,540)
            return False

        try:
            fit.run(job,ident,source,parent.anchor,lang,slot,pools,state,publish,stop,resume)
        except ColdRestore:
            return 'cold-restore'
    return 'fitted'
