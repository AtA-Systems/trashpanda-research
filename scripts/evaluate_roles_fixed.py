"""One fixed-budget holdout evaluation separate from 13B convergence testing."""
import argparse
import json
from pathlib import Path
import platform
import time

import torch
from trashpanda.cognition import data
from trashpanda.cognition.artifacts import write_json
from trashpanda.cognition.training import weight_hash
from scripts import redo_data, role_core, role_stats, run_roles_redo as training

PARENT = '5cfc5ebded96419875e41370c092365d78e29b78705def1a8c7c5ef45966c709'
SOURCES = ('scripts/evaluate_roles_fixed.py', 'docs/experiments/cognition-query-roles-fixed.md',
           'scripts/role_stats.py', 'scripts/role_core.py')


def verify_bundle(folder):
    if training.digest(folder / 'complete.json') != PARENT:
        raise ValueError('Wrong parent identity')
    done = json.loads((folder / 'complete.json').read_bytes())
    if done['status'] != 'inconclusive' or done['step'] != training.CAP:
        raise ValueError('Not the unscored terminal boundary')
    for name, expected in done['files'].items():
        if training.digest(folder / name) != expected:
            raise ValueError('Invalid parent file: ' + name)
    plan = json.loads((folder / 'plan.json').read_bytes())
    for name, expected in plan['files'].items():
        if training.digest(Path(name)) != expected:
            raise ValueError('Source mismatch: ' + name)
    seals = json.loads((folder / 'seals.json').read_bytes())
    if set(seals) != set(plan['initial']) or len(seals) != 6:
        raise ValueError('Incomplete inventory')
    return plan, seals, done['files']['plan.json']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--stream', action='store_true')
    args = parser.parse_args()
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    plan, seals, parent_hash = verify_bundle(args.parent)
    env = dict(torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
               python=platform.python_version(), vram=torch.cuda.get_device_properties(0).total_memory)
    if any(env[k] != plan[k] for k in ('torch', 'cuda', 'gpu', 'vram')):
        raise ValueError('Changed GPU environment')
    vocab = training.vocabulary()
    models = {}
    for seed in training.SEEDS:
        for key, fit in training.fresh(seed, vocab, 'cuda'):
            if fit[3] != plan['initial'][key]:
                raise ValueError('Changed initialization')
            training.restore_fit(args.parent / f'{key}.pt', fit, training.CAP, parent_hash)
            models[key] = fit[0].eval().requires_grad_(False)
    if {k: weight_hash(m) for k,m in models.items()} != seals:
        raise ValueError('Pre-evaluation seal mismatch')
    print('All six terminal checkpoints verified; regenerating splits', flush=True)
    splits = redo_data.generate()
    if {k: data.identity(v) for k,v in splits.items()} != plan['splits']:
        raise ValueError('Split mismatch')
    write_json(out / 'plan.json', dict(parent=PARENT, step=training.CAP, environment=env,
               sources={k: training.digest(Path(k)) for k in SOURCES}, seeds=plan['seeds'],
               seals=seals, test=plan['splits']['test'], revision=plan['revision']))
    predictions = []
    for seed in training.SEEDS:
        runs = {}
        for arm in role_core.ARMS:
            key = f'{seed}-{arm}'
            runs[arm] = role_core.predict(models[key], splits['test'])
            if weight_hash(models[key]) != seals[key]:
                raise ValueError('Post-evaluation seal mismatch')
            print('Scored and reverified', key, flush=True)
        predictions.append(runs)
    write_json(out / 'predictions.json', predictions)
    write_json(out / 'summary.json', role_stats.summarize(splits['test'], predictions))
    write_json(out / 'complete.json', dict(status='scored', step=training.CAP, seconds=time.monotonic()-start,
               files={p.name: training.digest(p) for p in out.glob('*.json')}))
    training.export(out, training.CAP, args.stream)


if __name__ == '__main__':
    main()
