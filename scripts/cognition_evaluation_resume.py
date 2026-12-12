"""Resume frozen comparisons without training; encode large FLOPs totals exactly.

Accepts the same arguments as scripts.cognition_baselines. Existing source hashes,
plan identities, checkpoints, selection and evaluation methods remain unchanged.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from scripts import cognition_baselines as worker
from trashpanda.train import seed_everything


def report_numbers(report):
    """Change only oversized baseline training FLOPs to an exact JSON float.

    These totals can exceed the canonical integer limit despite being exactly
    representable in binary64. Refuse rounding; leave all other fields alone.
    """
    if not isinstance(report, dict) or report.get('schema') != 'trashpanda.cognition.baseline.v1':
        return report
    value = report.get('cost', {}).get('training_flops')
    if type(value) is not int or abs(value) <= 2**53:
        return report
    try:
        encoded = float(value)
        exact = int(encoded) == value
    except (OverflowError, ValueError):
        exact = False
    if not exact:
        raise ValueError('Training FLOPs cannot be encoded as binary64 without rounding')
    return dict(report, cost=dict(report['cost'], training_flops=encoded))


def no_training(*args, **kwargs):
    raise RuntimeError('Training is prohibited in evaluation-only recovery')


def restore_only(plan, entry, source, root, drive, retrieval, deadline):
    name = f'seed-{entry["seed"]}-' + ('retrieval' if retrieval else 'no-retrieval')
    state = worker.restore_boundary(root / name, drive / name)
    if state is None or not state['complete']:
        raise ValueError('A completed verified trajectory is required: ' + name)
    if (state['plan'] != worker.identity(plan) or state['seed'] != entry['seed']
            or state['retrieval'] != retrieval):
        raise ValueError('Frozen continuation identity mismatch')
    print(f'RESTORED_COMPLETE {name} {state["updates"]}', flush=True)
    return state


def main():
    # Read only recovery paths here; frozen main validates the full argument set.
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--drive', type=Path, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    args, _ = parser.parse_known_args()
    if worker.digest(args.plan) != args.plan_sha256:
        raise ValueError('Plan file does not match its published hash')
    plan = worker.read(args.plan)
    worker.check_environment(plan)
    worker.check_source(plan)
    seed_everything(0)  # Restoring completed runs otherwise skips native seeding.
    output = args.root / 'reports'
    output.mkdir(parents=True, exist_ok=True)
    for path in sorted((args.drive / 'reports').glob('*.json')):
        if path.name.endswith('.receipt.json'):
            continue
        worker.verify(path, worker.digest(path))
        if worker.read(path)['plan'] != worker.identity(plan):
            raise ValueError('Existing report belongs to another comparison plan')
        (output / path.name).write_bytes(path.read_bytes())
        print('REUSED_VERIFIED_REPORT ' + path.name, flush=True)
    original_write = worker.artifacts.write_json
    original_train = worker.train
    original_trajectory = worker.run_trajectory
    try:
        worker.artifacts.write_json = lambda path, value: original_write(path, report_numbers(value))
        worker.train = no_training
        worker.run_trajectory = restore_only
        worker.main()
    finally:
        worker.artifacts.write_json = original_write
        worker.train = original_train
        worker.run_trajectory = original_trajectory


if __name__ == '__main__':
    main()
