"""COG-EXP-012: restore by digest, then optionally evaluate once (no training)."""
import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import torch

from trashpanda.cognition.artifacts import checkpoint_system, write_json
from trashpanda.train import seed_everything
from scripts.cognition_colab import digest, unpack_verified
from scripts.fidelity import preflight, stats, study, worlds

PLAN = worlds.REPORTS / 'interface-fidelity/plan.json'


def restore(archives, destination, expected):
    """Names can collide in a browser download. Match the original bytes instead."""
    indexed = {digest(p): p for p in archives}
    if len(archives) != 3 or set(indexed) != {r['checkpoint_sha256'] for r in expected}:
        raise ValueError('Expected three distinct, exact M1 archive digests')
    paths = []
    for item in expected:
        sha = item['checkpoint_sha256']
        paths.append(unpack_verified(indexed[sha], destination / str(item['seed']),
                                     dict(sha256=sha, artifact=item['checkpoint_id'])))
    preflight.verify_checkpoints(paths, expected)
    return paths


def environment():
    if not torch.cuda.is_available() or os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
        raise ValueError('Expected CUDA and deterministic cuBLAS configuration')
    return dict(torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
                python='.'.join(map(str, sys.version_info[:2])))


def evaluate(paths, splits, plan, output, deadline):
    output.mkdir(parents=True, exist_ok=False)
    weights = {}
    for split in ('validation', 'test'):
        rows = splits[split]
        runs = []
        for path, expected in zip(paths, plan['checkpoints'], strict=True):
            seed = expected['seed']
            seed_everything(seed)
            system, _, meta, _, artifact = checkpoint_system(path)
            if (artifact != expected['checkpoint_id'] or system.config.seed != seed or
                    system.config.device != 'cuda' or meta['stage'] is not None):
                raise ValueError('Unexpected model or unfinished checkpoint')
            run = study.measure(system, rows, deadline)
            del system
            if weights.setdefault(seed, run['weights']) != run['weights']:
                raise ValueError('Checkpoint changed between splits')
            write_json(output / f'{split}-{seed}.json', run)
            runs.append(run)
            print(split, seed, 'complete', flush=True)
        write_json(output / f'{split}-summary.json', stats.summarize(rows, runs))
        if split == 'validation':
            projected = sum(r['seconds'] for r in runs) * len(splits['test']) / len(rows)
            if time.monotonic() + 1.25 * projected >= deadline:
                raise TimeoutError('Insufficient time for all test seeds')
    if time.monotonic() >= deadline:
        raise TimeoutError('No completion receipt after deadline')
    receipts = {p.name: digest(p) for p in sorted(output.glob('*.json'))}
    write_json(output / 'complete.json', dict(plan=digest(PLAN), files=receipts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archives', nargs=3, type=Path)
    parser.add_argument('--output', type=Path, help='Evaluate only with an external allocation timestamp')
    parser.add_argument('--allocated-at', type=int, help='Original UTC Unix allocation start in seconds')
    args = parser.parse_args()
    if (args.output is None) != (args.allocated_at is None):
        parser.error('Provide both --output and --allocated-at, or neither for offline verification')
    frozen = json.loads(PLAN.read_bytes())
    for path, sha in frozen['files'].items():
        if digest(worlds.ROOT / path) != sha:
            raise ValueError(f'Frozen input changed: {path}')
    if args.output is not None:
        elapsed = time.time() - args.allocated_at
        remaining = frozen['session_seconds'] - frozen['release_reserve_seconds'] - elapsed
        if elapsed < 0 or remaining <= 0:
            raise TimeoutError('Invalid or expired allocation')
        deadline = time.monotonic() + remaining
        if environment() != frozen['environment']:
            raise ValueError('Unexpected execution environment')
    splits = worlds.generate()
    candidate = json.loads(preflight.CANDIDATE.read_bytes())
    if preflight.manifest(splits) != candidate:
        raise ValueError('Candidate identity mismatch')
    with TemporaryDirectory() as tmp:
        paths = restore(args.archives, Path(tmp), candidate['checkpoints'])
        print('All M1 archive hashes, checkpoint identities and splits verified.', flush=True)
        if args.output is not None:
            evaluate(paths, splits, candidate, args.output, deadline)


if __name__ == '__main__':
    main()
