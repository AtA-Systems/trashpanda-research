"""Experiment 6: freeze, restart-test and run a partial-vocabulary alignment study."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import torch

from scripts import interchangeable_bits as bits
from scripts.swaps import run, transfer, transfer_stats

CEILING = 4 * 3600


def sources():
    paths = ('scripts/swaps/transfer_run.py', 'scripts/swaps/transfer_stats.py')
    return run.sources('transfer') | {p: bits.digest(bits.ROOT / p) for p in paths}


def freeze():
    runs = {}
    for seed in (run.PILOT, *run.SEEDS):
        specs = transfer.specs(seed)
        hashes = {s['id']: {split: bits.data_digest(transfer.data(s, split)) for split in run.SPLITS}
                  for s in specs}
        support, heldout = transfer.partition(seed)
        if (len(set(support)) != 32 or len(set(heldout)) != 32
                or set(support) | set(heldout) != set(range(64))):
            raise ValueError('Invalid correspondence split')
        runs[str(seed)] = dict(specs=specs, inputs=hashes, support=support, heldout=heldout,
                               test=None if seed == run.PILOT else bits.data_digest(transfer.test_data(seed)))
    return dict(schema='transfer.v1', study='transfer', design=transfer.DESIGN,
                primary='Mean over seeds and both directions of held-out exact ID accuracy '
                        'at 16 pairs minus unaligned accuracy, percentage points',
                uncertainty='4000 paired meaning-cluster bootstrap draws within seed; RNG 0',
                gpu='Tesla T4', torch='2.14.1+cu130', shared_ceiling_seconds=CEILING,
                optimizer='AdamW, batch 128, clip 1, zero decay',
                selection='Earliest minimum of own validation loss every 100 steps',
                pilot='97: 4 vs 2/save/fresh-process/2, rtol=1e-5 atol=1e-6',
                source_files=sources(), runs=runs)


def research(plan, store, hardware, deadline):
    pid = bits.identity(plan)
    data = store.get('results')
    if data is None:
        checkpoints = []
        for seed in run.SEEDS:
            config = plan['runs'][str(seed)]
            key = f'seed-{seed}'
            blob = store.get(key)
            if blob is None:
                states = run.train(transfer, config, 'cuda', deadline, 'research')
                blob = run.pack(dict(seed=seed, plan=pid, states=states))
                store.put(key, blob)
            checkpoints.append(run.unpack(blob, pid, seed))
        # No test scoring or alignment until *all* independent fits are sealed.
        rows = []
        for seed, states in zip(run.SEEDS, checkpoints, strict=True):
            config = plan['runs'][str(seed)]
            row = run.evaluate(transfer, seed, config, states, 'cuda')
            if set(row['labels']) != set(config['heldout']):
                raise ValueError('Unexpected evaluation meaning')
            rows.append(row)
        data = run.encode(dict(study='transfer', plan=pid, hardware=hardware, seeds=rows))
        transfer_stats.summarize(json.loads(data))
        store.put('results', data)
    if json.loads(data)['plan'] != pid:
        raise ValueError('Mismatched results')
    marker = run.encode(dict(plan=pid, results_sha256=hashlib.sha256(data).hexdigest(), status='complete'))
    previous = store.get('complete')
    if previous is None:
        store.put('complete', marker)
    elif previous != marker:
        raise ValueError('Mismatched completion marker')


def execute(plan, phase, store, deadline):
    if not 120 < deadline - time.time() <= CEILING:
        raise ValueError('Invalid four-hour deadline')
    bits.seed_everything(0)
    hardware = dict(gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__),
                    cuda=torch.version.cuda, python=platform.python_version(),
                    vram=torch.cuda.get_device_properties(0).total_memory,
                    deterministic=torch.are_deterministic_algorithms_enabled(),
                    warn_only=torch.is_deterministic_algorithms_warn_only_enabled())
    if (plan['study'] != 'transfer' or sources() != plan['source_files']
            or hardware['gpu'] != plan['gpu'] or hardware['torch'] != plan['torch']
            or not hardware['deterministic'] or hardware['warn_only']
            or plan['shared_ceiling_seconds'] != CEILING):
        raise ValueError('Frozen sources, budget or CUDA environment mismatch')
    pid = bits.identity(plan)
    config = plan['runs'][str(run.PILOT)]
    expected = run.encode(dict(study='transfer', plan=pid, seed=run.PILOT, hardware=hardware,
                               models=sorted(config['inputs']), status='verified'))
    if phase == 'initial':
        if store.get('boundary') is None:
            states = run.train(transfer, config, 'cuda', deadline, phase)
            store.put('boundary', run.pack(dict(seed=run.PILOT, plan=pid, states=states)))
    elif phase == 'resume':
        saved = run.unpack(store.get('boundary'), pid, run.PILOT)
        run.train(transfer, config, 'cuda', deadline, phase, saved)
        store.put('pilot', expected)
    elif phase == 'research':
        if store.get('pilot') != expected:
            raise ValueError('Require the matching fresh-process pilot')
        research(plan, store, hardware, deadline)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['freeze', 'initial', 'resume', 'research'])
    parser.add_argument('study', choices=['transfer'])
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--sha256')
    parser.add_argument('--deadline', type=float)
    parser.add_argument('--directory', type=Path, help='Durable filesystem instead of controller')
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.phase == 'freeze':
        if args.plan.exists():
            raise FileExistsError('Never overwrite an existing plan')
        bits.write(args.plan, freeze())
        print('Plan SHA256:', bits.digest(args.plan))
        return
    if bits.digest(args.plan) != args.sha256 or args.deadline is None:
        parser.error('Expected frozen plan SHA256 and absolute deadline')
    store = run.Artifacts(args.directory)
    execute(bits.read(args.plan), args.phase, store, args.deadline)
    if args.phase == 'research' and args.directory:
        for key in ('pilot', 'results', 'complete'):
            (args.directory / (key + '.json')).write_bytes(store.get(key))


if __name__ == '__main__':
    main()
