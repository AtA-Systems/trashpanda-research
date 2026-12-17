"""14H worker stages. No provider, remote credentials or sealed test inputs."""
from copy import deepcopy
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from scripts import e14h_result as r, e14h_fit as fit, e14h_origin as origin
from scripts.e14g_runner import data
from scripts.e14f_identity import require, same
from scripts.e14_lock import digest
from trashpanda.cognition.training import weight_hash
from trashpanda.provenance.core import parse_json


class ColdRestore(Exception):
    """The first verified publication ends this process."""


def run(root,m,request,emit,device='cuda'):
    r.check_manifest(m)
    r.clock(m)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    with sdpa_kernel(SDPBackend.MATH):
        return _execute(Path(root),m,request,emit,device)


def _execute(root,m,request,emit,device):
    state = root/'state'
    inputs = root/'inputs'
    manifest = parse_json((inputs/'manifest.json').read_bytes())
    require(digest(manifest) == m['inputs'],'Manifest mismatch')
    train = data(root,m)
    op = request['op']

    def load(job):
        parent,role,opt,stream = origin.load(inputs,manifest,job,train,device)
        b = m['sources'][job['input']]
        require(weight_hash(parent)==b['parent_sha'] and weight_hash(parent.anchor)==b['anchor_sha']
                and weight_hash(role)==b['early_sha' if job['origin']==14000 else 'source_sha'],'Origin mismatch')
        return parent,role,opt,stream

    if op == 'audit':
        from scripts.e14g_audit import evaluate
        fitted = request['fitted']
        frozen = fitted['seal']
        pubs = fitted['pubs']
        same(r.seal(m,pubs,fitted['drill'],fitted['preflight'],frozen['time']), frozen, 'Fit seal')
        pools = data(root,m,True)
        for job,i in zip(r.JOBS,r.TERMINALS,strict=True):
            r.clock(m)
            parent,role,opt,stream = load(job)
            source = deepcopy(role).eval().requires_grad_(False)
            h = pubs[i]['sha']
            component,meta = fit.load(job,r.identity(m,job),role,opt,stream,parent.anchor,state/(h+'.pt'),h)
            same(meta,pubs[i]['metadata'],'Terminal restore mismatch')
            a = evaluate(parent,source,component,job['language'],job['diagnostic_slot'],pools,False)
            emit('audit',dict(key=job['key'],seal=digest(frozen),sha=h,audit=a))
        return 'audited'

    require(op in ('pilot','resume') and not (root/'validation.gz').exists(),'No training after seal')
    if op == 'pilot':
        require(not state.exists(),'Prior state')
        pre = fit.preflight(device,root/'synthetic')
        pre['origins'] = {}
        for key,job in r.SOURCES.items():
            info = origin.verify(inputs,manifest,job,train,device)
            r.check_origin(m['sources'][key],info)
            require(info['cuda_rng_applied'] is True,'Expected CUDA RNG roundtrip')
            pre['origins'][key] = info
        emit('preflight',pre)
    else:
        first = request['first']
        r.publication(m,[first],0)
        job = r.JOBS[0]
        parent,role,opt,stream = load(job)
        _,meta = fit.load(job,r.identity(m,job),role,opt,stream,parent.anchor,root/'restored.pt',first['sha'])
        same(meta,first['metadata'],'External restore metadata')
        emit('drill',dict(sha=first['sha'],metadata=digest(meta)))

    for i,job in enumerate(r.JOBS):
        r.clock(m,720)
        parent,role,opt,stream = load(job)
        resume = (root/'restored.pt',first['sha']) if op=='resume' and not i else None

        def publish(path,h,metadata):
            require(weight_hash(parent)==m['sources'][job['input']]['parent_sha'],'Partner drift')
            r.clock(m,720)
            emit('save',dict(sha=h,metadata=metadata),path)
            if op == 'pilot':
                raise ColdRestore()

        def stop():
            r.clock(m,720)
            return False

        try:
            fit.run(job,r.identity(m,job),role,opt,stream,parent.anchor,train,state,publish,stop,resume)
        except ColdRestore:
            return 'cold-restore'
    return 'fitted'
