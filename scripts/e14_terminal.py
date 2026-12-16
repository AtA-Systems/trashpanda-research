"""14D fit entry and one-shot 14B/C or D terminal scoring. No allocation logic."""
import argparse
import json
import os
from pathlib import Path
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
import transformers
import sys

from scripts import e14_lock as lock, e14_state as state, e14_worker as worker


def load_model(record, trial, root, device):
    sha = record['hashes'][trial['key']]
    identity = dict(base=record['base'], trial=trial, step=trial['end'])
    saved = state._read(root / (sha + '.pt'), identity, sha)
    if saved['history'][-1]['step'] != trial['end']:
        raise ValueError('Nonterminal history')
    model = worker.api(trial['arm']).build(trial['arm'], trial['seed'], device, batch_size=trial['size'])
    state._weights(model, saved['weights'])
    return model.eval()


def evaluate(request, pools, root, device):
    from scripts import e14_scoring, e14_inference
    record, key, scope = request['seal'], request['key'], request['scope']
    if record['base'] != request['base'] or lock.digest(record) != request['claim']:
        raise ValueError('Wrong scoring authorization')
    # Second local barrier in addition to the durable external controller claim.
    lock.claim(root / 'scored', record, key, scope)
    trial = next(t for t in lock.jobs() if t['key'] == key)
    model = load_model(record, trial, root, device)
    panel = Path('sealed.json.gz')
    if worker.digest(panel) != request['panel']:
        raise ValueError('Panel transfer mismatch')
    data = e14_scoring.load(panel)
    profile = None
    if scope == 'main':
        profile = e14_inference.profile(model, pools['validation'])
        start = time.perf_counter()
        result = e14_scoring.score(model, data)
    else:
        from scripts import e14_refit, e14_swap
        prefix = next(t for t in lock.jobs() if t['endpoint'] == 'C' and
                      t['seed'] == trial['seed'] and t['arm'] == 'prefix')
        structured = load_model(record, prefix, root, device)
        parts = {}
        for t in lock.refits():
            if t['parent_key'] == key:
                sha = record['hashes'][t['key']]
                identity = dict(base=record['base'], trial=t, step=t['end'])
                parts[t['role'], t['language']] = e14_refit.load_component(
                    root / (sha + '.pt'), identity, sha, device)
                if parts[t["role"], t["language"]].parent_sha != record["hashes"][key]:
                    raise ValueError("Unmatched replacement parent")
        start = time.perf_counter()
        result = e14_swap.score(model, structured, parts, data)
    return dict(key=key, scope=scope, seal=request['claim'], panel=request['panel'],
                profile=profile, result=result, seconds=time.perf_counter()-start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', required=True, type=json.loads)
    req = parser.parse_args().request
    base = req['base']
    lock.check_base(base)
    env = [str(torch.__version__), torch.version.cuda, transformers.__version__, sys.version.split()[0]]
    if (env != base['env'] or os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8'
            or torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != 'Tesla T4'
            or not base['start'] <= time.time() < base['deadline']-180):
        raise ValueError('Changed environment or deadline')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    source = Path('pools.json.gz')
    if worker.digest(source) != base['pools']:
        raise ValueError('Changed pools')
    root = Path('state')
    with sdpa_kernel(SDPBackend.MATH):
        pools = worker.load(source)
        if 'trial' in req:
            from scripts import e14_refit
            if req['trial'] not in lock.refits() or Path('sealed.json.gz').exists():
                raise ValueError('Ineligible replacement fit')
            e14_refit.run(req, pools, 'cuda', root)
        else:
            output = evaluate(req, pools, root, 'cuda')
            path = root / 'scored' / (req['scope'] + '-' + req['key'] + '.json')
            with path.open('x') as f:
                json.dump(output, f, allow_nan=False, separators=(',', ':'))
            print(worker.digest(path))


if __name__ == '__main__':
    main()
