"""14A-P2. Bounded synthetic T4 throughput study, no experiment data or scoring."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import os
import platform
import random
import sys
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
import transformers

from scripts import e14_decode, e14_lm, e14_mod, role_data
from scripts.e14_profile import STAGES, ROUTES, fingerprint
from scripts.e14_sizes import SIZES

SEED = 14500
WARM, TIMED = 4, 16


def training_rows(i, size, lane):
    rng = random.Random(14600 + lane * 100 + i)
    return [row for _ in range(size // 8) for group in role_data.GROUPS[:4]
            for row in role_data.sample(rng, group, False)]


def panel():
    rng = random.Random(14800)
    return [t for _ in range(128) for group in role_data.GROUPS[:4]
            for t in role_data.intervene(rng, role_data.sample(rng, group, False))]


def api(arm):
    return e14_lm if arm.startswith('M') else e14_mod


def fit(arm, size, lane):
    model = api(arm).build(arm, SEED + lane, 'cuda', batch_size=size)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=.0003, weight_decay=.01, foreach=False)
    return model, opt, torch.cuda.Stream()


def update(state, i, size, lane):
    model, opt, stream = state
    with torch.cuda.stream(stream):
        rows = training_rows(i, size, lane)
        opt.zero_grad(set_to_none=True)
        loss = api(model.arm).loss(model, model.arm, rows, *ROUTES[i % 4])
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        stream.synchronize()


def train(arm, size, mode, deadline):
    lanes = range(1 if mode == 'single' else 2)
    states = [fit(arm, size, lane) for lane in lanes]
    torch.cuda.synchronize()
    seconds = []
    with ThreadPoolExecutor(max_workers=len(lanes)) as pool:
        for i in range(WARM + TIMED):
            if time.time() >= deadline:
                raise TimeoutError('Worker cutoff')
            start = time.perf_counter()
            if mode == 'concurrent':
                jobs = [pool.submit(update, states[j], i, size, j) for j in lanes]
                for job in jobs:
                    job.result()
            else:
                for j in lanes:
                    update(states[j], i, size, j)
            if i >= WARM:
                seconds.append(time.perf_counter() - start)
    hashes = [fingerprint(model, opt) for model, opt, _ in states]
    return dict(seconds=seconds, rows_s=size * TIMED * len(lanes) / sum(seconds), hashes=hashes)


@torch.inference_mode()
def generation(arm, size, rows, deadline, reference):
    model = api(arm).build(arm, SEED, 'cuda', batch_size=size).eval()
    for route in ROUTES:
        e14_decode.decode(model, rows[:size], *route)
    torch.cuda.synchronize()
    outputs, seconds = [], []
    for route in ROUTES:
        start = time.perf_counter()
        for i in range(0, len(rows), size):
            if time.time() >= deadline:
                raise TimeoutError('Worker cutoff')
            outputs.extend(e14_decode.decode(model, rows[i:i+size], *route))
        torch.cuda.synchronize()
        seconds.append(time.perf_counter() - start)
    if len(outputs) != 8192:
        raise ValueError('Incomplete synthetic panel')
    if not reference:
        reference.extend(outputs)
    return dict(seconds=seconds, rows_s=len(outputs) / sum(seconds),
                changed=sum(a != b for a, b in zip(outputs, reference, strict=True)),
                exhausted=sum(int(exhausted) for _, exhausted in outputs))


def schedule():
    for arm in STAGES:
        for size in SIZES:
            yield 'single', arm, size
        for mode in ('serial', 'concurrent'):
            yield mode, arm, 16
        if arm != 'prefix':
            for size in SIZES:
                yield 'decode', arm, size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--approved-t4-deadline', type=int, required=True)
    deadline = parser.parse_args().approved_t4_deadline
    if not (0 < deadline-time.time() <= 3300 and os.getenv('CUBLAS_WORKSPACE_CONFIG') == ':4096:8'
            and torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == 'Tesla T4'):
        raise ValueError('Wrong environment or deadline')
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    rows = panel()
    results, references = [], {}
    with sdpa_kernel(SDPBackend.MATH):
        for mode, arm, size in schedule():
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            print(mode, arm, size, file=sys.stderr, flush=True)
            try:
                if mode == 'decode':
                    item = generation(arm, size, rows, deadline, references.setdefault(arm, []))
                else:
                    item = train(arm, size, mode, deadline)
            except torch.cuda.OutOfMemoryError:
                if mode not in ('single', 'decode') or size == 16:
                    raise
                item = dict(oom=True)
            item.update(mode=mode, arm=arm, size=size, peak_bytes=torch.cuda.max_memory_allocated(),
                        reserved_bytes=torch.cuda.max_memory_reserved())
            results.append(item)
            print(json.dumps(item), file=sys.stderr, flush=True)
    print(json.dumps(dict(seed=SEED, device=torch.cuda.get_device_name(),
                          memory=torch.cuda.get_device_properties(0).total_memory,
                          cuda=torch.version.cuda, python=platform.python_version(), torch=torch.__version__,
                          transformers=transformers.__version__, results=results), indent=2))


if __name__ == '__main__':
    main()
