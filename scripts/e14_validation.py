"""14A paired generation benchmark. CPU by default, synthetic rows only."""
import argparse
import json
import os
import platform
from statistics import mean
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
import transformers

from scripts import e14_decode as paths, e14_mod
from scripts.e14_profile import ROUTES, STAGES
from scripts.e14_scale import SEED, api, panel


@torch.inference_mode()
def generate(model, rows, size, *, optimized):
    """Preserve input and route order. Never retain state across calls or models."""
    if not rows or size < 1 or model.training:
        raise ValueError('Expected nonempty panel, positive batch and eval model')
    if not optimized:
        return {route: [out for i in range(0, len(rows), size)
                        for out in paths.decode(model, rows[i:i+size], *route)] for route in ROUTES}
    if model.arm in ('M', 'M+'):
        return {route: paths.decode_cached(model, rows, *route, max_batch=size) for route in ROUTES}
    result = {route: [] for route in ROUTES}
    for src in e14_mod.LANGS:
        for i in range(0, len(rows), size):
            outputs = paths.decode_destinations(model, rows[i:i+size], src)
            for dst, values in outputs.items():
                result[src, dst].extend(values)
    return result


def measure(arm, rows, size, device, deadline):
    model = api(arm).build(arm, SEED, device).eval()
    cuda = device == 'cuda'

    def clock():
        if cuda:
            torch.cuda.synchronize()
            if time.time() >= deadline:
                raise TimeoutError('Worker cutoff')
        return time.perf_counter()

    def run(optimized, subset):
        clock()
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        start = clock()
        outputs = generate(model, subset, size, optimized=optimized)
        elapsed = clock() - start
        if tuple(outputs) != ROUTES or any(len(v) != len(subset) for v in outputs.values()):
            raise ValueError('Incomplete panel')
        return outputs, elapsed, torch.cuda.max_memory_allocated() if cuda else None

    warm = rows[:size]
    if run(False, warm)[0] != run(True, warm)[0]:
        raise ValueError(f'{arm}: warmup parity failure')
    timings = {'baseline': [], 'optimized': []}
    peaks = {'baseline': [], 'optimized': []}
    reference = None
    for optimized in (False, True, True, False):
        outputs, elapsed, peak = run(optimized, rows)
        key = 'optimized' if optimized else 'baseline'
        if reference is None:
            reference = outputs
        if outputs != reference:
            raise ValueError(f'{arm}: text, order or exhaustion changed')
        timings[key].append(elapsed)
        if cuda:
            peaks[key].append(peak)
    return dict(seconds=timings, peak_bytes=peaks, speedup=mean(timings['baseline'])/mean(timings['optimized']),
                answers_per_pass=len(rows)*len(ROUTES), mismatches=0,
                exhausted=sum(done for values in reference.values() for _, done in values))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--approved-t4-deadline', type=int)
    deadline = parser.parse_args().approved_t4_deadline
    if deadline is not None and not (0 < deadline-time.time() <= 1500 and
            os.getenv('CUBLAS_WORKSPACE_CONFIG') == ':4096:8' and torch.cuda.device_count() == 1
            and torch.cuda.get_device_name() == 'Tesla T4'):
        raise ValueError('Wrong pilot hardware or deadline')
    device, size, n = ('cpu', 64, 64) if deadline is None else ('cuda', 512, 2048)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    rows = panel()[:n]
    with sdpa_kernel(SDPBackend.MATH):
        stages = {arm: measure(arm, rows, size, device, deadline) for arm in STAGES[1:]}
    print(json.dumps(dict(seed=SEED, panel_seed=14800, rows=n, batch=size, stages=stages,
                          python=platform.python_version(), torch=torch.__version__,
                          transformers=transformers.__version__,
                          device=torch.cuda.get_device_name() if deadline else 'cpu'), indent=2))


if __name__ == '__main__':
    main()
