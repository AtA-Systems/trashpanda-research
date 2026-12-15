"""14A synthetic-only accounting. No allocation, data manifests or scoring."""
import argparse
from collections import Counter
from hashlib import sha256
import io
import itertools
import json
import os
from pathlib import Path
import platform
import random
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils._python_dispatch import TorchDispatchMode
import transformers

from scripts import role_data
from trashpanda.cognition.costs import _count, METHODOLOGY

STAGES = ('prefix', 'S', 'J', 'J0', 'M', 'M+')
ROUTES = tuple(itertools.product(('en', 'es'), repeat=2))
SEED = 14200


def fixture(index):
    rng = random.Random(14201 + index)
    return [row for g in role_data.GROUPS[:4] for _ in range(2)
            for row in role_data.sample(rng, g, False)]


def endpoints(blocks):
    """All costs are integer FLOPs per complete four-direction block."""
    if set(blocks) != set(STAGES) or any(type(v) is not int or v <= 0 for v in blocks.values()):
        raise ValueError('Incomplete cost table')
    prefix = 2500 * blocks['prefix']
    cap = prefix + 1250 * blocks['J']
    rows = {}
    for arm in STAGES[1:]:
        fork = arm in ('S', 'J')
        fixed = prefix if fork else 0
        n, short = divmod(cap - fixed, blocks[arm])
        if not n or 100 * short > cap:
            raise ValueError(f'{arm}: unreachable or >1% short of C')
        steps = 4 * n + 10000 * fork
        rows[arm] = dict(C_steps=steps, C_flops=cap-short, C_shortfall=short,
                         C_over_P_steps=steps/20000,
                         P_flops=fixed + (2500 if fork else 5000) * blocks[arm])
    return dict(cap=cap, prefix=prefix, arms=rows,
                physical_P=sum(r['P_flops'] for r in rows.values())-prefix,
                physical_C=sum(r['C_flops'] for r in rows.values())-prefix)


class Products(TorchDispatchMode):
    """Check the upstream formulas independently as 2*b*m*k*n, math SDPA only."""
    def __init__(self):
        super().__init__()
        self.products = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = func._schema.name
        if name in ('aten::mm', 'aten::bmm', 'aten::addmm', 'aten::baddbmm'):
            i = int('add' in name)
            a, b = args[i:i+2]
            self.products[name] += 2 * a.numel() * b.size(-1)
        elif 'flash_attention' in name or 'efficient_attention' in name:
            raise ValueError('Fused attention invalidates shape audit')
        return func(*args, **(kwargs or {}))


def trace(call):
    with Products() as check:
        total, ops = _count(call)
    if not total or total != sum(check.products.values()):
        raise ValueError(f'Unverified product coverage: {ops}, {check.products}')
    return total, ops


def fingerprint(model, opt):
    h = sha256()
    for name, tensor in model.state_dict().items():
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    for key, state in opt.state_dict()['state'].items():
        for name, tensor in sorted(state.items()):
            h.update(f'{key}:{name}'.encode())
            h.update(tensor.cpu().numpy().tobytes())
    return h.hexdigest()


def profile(arm, device, deadline=None, reference=None):
    from scripts import e14_lm, e14_mod
    api = e14_lm if arm.startswith('M') else e14_mod
    cuda = device == 'cuda'

    def clock():
        if cuda:
            torch.cuda.synchronize()
            if time.time() >= deadline:
                raise TimeoutError('Pilot deadline')
        return time.perf_counter()

    def fresh():
        model = api.build(arm, SEED, device)
        params = [p for p in model.parameters() if p.requires_grad]
        return model, torch.optim.AdamW(params, lr=.0003, weight_decay=.01, foreach=False)

    clock()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    model, opt = fresh()
    routes = {}

    def step(i, count=False):
        src, dst = ROUTES[i % 4]
        batch = fixture(i)
        opt.zero_grad(set_to_none=True)

        def backward():
            loss = api.loss(model, arm, batch, src, dst)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite fixture')
            loss.backward()

        if count:
            total, ops = trace(backward)
            routes[src+'-'+dst] = dict(flops=total, ops=ops)
        else:
            backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()

    for i in range(4):
        step(i, True)
    if reference is not None:
        for route, row in routes.items():
            if reference[arm]['routes'][route]['flops'] != row['flops']:
                raise ValueError(f'{arm}/{route}: device cost differs from CPU')
    start = clock()
    buf = io.BytesIO()
    torch.save(dict(weights=model.state_dict(), optimizer=opt.state_dict(), next=4,
                    cpu=torch.get_rng_state(), gpu=torch.cuda.get_rng_state() if cuda else None), buf)
    save = clock()-start
    step(4)
    expected = fingerprint(model, opt)
    del model, opt
    start = clock()
    model, opt = fresh()
    buf.seek(0)
    state = torch.load(buf, weights_only=True, map_location='cpu')
    model.load_state_dict(state['weights'])
    opt.load_state_dict(state['optimizer'])
    torch.set_rng_state(state['cpu'])
    if cuda:
        torch.cuda.set_rng_state(state['gpu'])
    restore = clock()-start
    step(state['next'])
    if fingerprint(model, opt) != expected:
        raise ValueError('Next-update mismatch')
    row = dict(routes=routes, replay=expected, checkpoint_bytes=buf.getbuffer().nbytes,
               trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))
    if cuda:
        timings = []
        for i in range(5, 25):
            start = clock()
            step(i)
            timings.append(clock()-start)
        row.update(seconds=timings, peak_bytes=torch.cuda.max_memory_allocated(),
                   save_seconds=save, restore_seconds=restore, rows_per_second=320/sum(timings))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--approved-t4-deadline', type=int, help='absolute Unix worker cutoff, pilot only')
    deadline = parser.parse_args().approved_t4_deadline
    device = 'cpu' if deadline is None else 'cuda'
    if deadline is not None and not (0 < deadline-time.time() <= 1500 and
            os.getenv('CUBLAS_WORKSPACE_CONFIG') == ':4096:8' and torch.cuda.device_count() == 1
            and torch.cuda.get_device_name() == 'Tesla T4'):
        raise ValueError('Wrong pilot environment or deadline')
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    reference = None
    if deadline is not None:
        record = Path('reports/cognition/e14a/cpu.json')
        reference = json.loads(record.read_bytes())['stages']
    with sdpa_kernel(SDPBackend.MATH):
        stages = {a: profile(a, device, deadline, reference) for a in STAGES}
    blocks = {a: sum(v['flops'] for v in s['routes'].values()) for a,s in stages.items()}
    print(json.dumps(dict(seed=SEED, python=platform.python_version(), torch=torch.__version__,
                          transformers=transformers.__version__, methodology=METHODOLOGY,
                          device=torch.cuda.get_device_name() if deadline else 'cpu',
                          stages=stages, blocks=blocks, endpoints=endpoints(blocks)), indent=2))


if __name__ == '__main__':
    main()
