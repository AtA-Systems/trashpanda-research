"""13A CPU study. Seal every fitted model before the first test prediction."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory
import time

import torch
from trashpanda.cognition.artifacts import write_json
from trashpanda.cognition.training import weight_hash
from trashpanda.provenance.core import canonical_bytes, sha256_bytes
from trashpanda.train import seed_everything
from scripts import query_core, query_data, query_stats, run_slots
from scripts.run_fidelity import restore, digest
from scripts.slot_probe import load_cpu

ROOT = run_slots.ROOT
PLAN = run_slots.PLAN.parent.parent / 'query-training/plan.json'


def manifest(data):
    parent = json.loads(run_slots.PLAN.read_bytes())
    for name, expected in parent['files'].items():
        if digest(ROOT / name) != expected:
            raise ValueError('Parent source mismatch')
    sources = [run_slots.PLAN, ROOT / 'docs/experiments/cognition-query-training.md',
               *(ROOT / f'scripts/{name}.py' for name in ('query_data','query_core','query_stats','run_query'))]
    return dict(study='COG-EXP-013A.v1', checkpoints=parent['checkpoints'],
                files={str(p.relative_to(ROOT)): digest(p) for p in sources},
                datasets={k: sha256_bytes(canonical_bytes(v)) for k, v in data.items()},
                updates=400, batch=16, seconds=3600, device='cpu', workers=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('archives', type=Path, nargs=3)
    args = parser.parse_args()
    start = time.monotonic()
    torch.set_num_threads(1)
    plan = json.loads(PLAN.read_bytes())
    data = query_data.generate()
    if manifest(data) != plan or len(data['train']) != plan['updates'] or any(
            len(b)*2 != plan['batch'] for b in data['train']):
        raise ValueError('Frozen plan mismatch')
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    models, training = {}, {}
    with TemporaryDirectory() as tmp:
        paths = restore(args.archives, Path(tmp), plan['checkpoints'])
        for seed, path in enumerate(paths):
            seed_everything(seed)
            models[seed, 'frozen'] = load_cpu(path, plan['checkpoints'][seed])
    for seed in range(3):
        for arm in query_core.ARMS[1:]:
            models[seed, arm] = deepcopy(models[seed, 'frozen'])

    def train(key):
        t = time.monotonic()
        report = query_core.fit(models[key], data['train'], key[1])
        report['seconds'] = time.monotonic()-t
        print('Sealed', key, report['seconds'], flush=True)
        return report

    keys = [k for k in models if k[1] != 'frozen']
    with ThreadPoolExecutor(plan['workers']) as pool:
        for key, report in zip(keys, pool.map(train, keys), strict=True):
            training[f'{key[0]}-{key[1]}'] = report
    write_json(out / 'training.json', training)

    def evaluate(key):
        seed, arm = key
        system = models[key]
        expected = (plan['checkpoints'][seed] if arm == 'frozen' else training[f'{seed}-{arm}'])['weights']
        if weight_hash(system) != expected:
            raise ValueError('Seal mismatch')
        result = query_core.predict(system, data['test'])
        if weight_hash(system) != expected:
            raise ValueError('Evaluation changed weights')
        return result

    predictions = [{} for _ in range(3)]
    with ThreadPoolExecutor(plan['workers']) as pool:
        for (seed, arm), result in zip(models, pool.map(evaluate, models), strict=True):
            predictions[seed][arm] = result
    write_json(out / 'predictions.json', predictions)
    write_json(out / 'summary.json', query_stats.summarize(data['test'], predictions))
    elapsed = time.monotonic()-start
    if elapsed >= plan['seconds']:
        raise TimeoutError
    write_json(out / 'complete.json', dict(plan=digest(PLAN), seconds=elapsed, python=platform.python_version(),
               torch=str(torch.__version__), source=subprocess.check_output(
                   ['git','-C',ROOT,'rev-parse','HEAD'], text=True).strip(),
               files={p.name: digest(p) for p in out.glob('*.json')}))


if __name__ == '__main__':
    main()
