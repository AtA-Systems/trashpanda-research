"""13B: compare two layouts at fixed parameter, supervision and slot budgets."""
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
from scripts import query_core, role_core, role_data, role_stats, run_query
from scripts.run_fidelity import restore, digest
from scripts.slot_probe import load_cpu

ROOT = run_query.ROOT
PLAN = run_query.PLAN.parent.parent / 'query-roles/plan.json'


def manifest(data):
    for path in (run_query.PLAN, run_query.run_slots.PLAN):
        parent = json.loads(path.read_bytes())
        if any(digest(ROOT / name) != expected for name,expected in parent['files'].items()):
            raise ValueError('Historical source mismatch')
    sources = [run_query.PLAN, ROOT / 'docs/experiments/cognition-query-roles.md',
               *(ROOT / f'scripts/{name}.py' for name in ('role_data','role_core','role_stats','run_roles'))]
    return dict(study='COG-EXP-013B.v1', checkpoints=parent['checkpoints'],
                files={str(p.relative_to(ROOT)): digest(p) for p in sources},
                datasets={k: sha256_bytes(canonical_bytes(v)) for k,v in data.items()},
                updates=400, batch=16, seconds=3600, device='cpu', workers=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('archives', type=Path, nargs=3)
    args = parser.parse_args()
    start = time.monotonic()
    torch.set_num_threads(1)
    plan = json.loads(PLAN.read_bytes())
    data = role_data.generate()
    if manifest(data) != plan or len(data['train']) != plan['updates'] or any(
            len(b)*2 != plan['batch'] for b in data['train']):
        raise ValueError('Frozen plan mismatch')
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    models, counts = {}, []
    with TemporaryDirectory() as tmp:
        paths = restore(args.archives, Path(tmp), plan['checkpoints'])
        for seed, path in enumerate(paths):
            seed_everything(seed)
            base = load_cpu(path, plan['checkpoints'][seed])
            counts.append(role_core.counts(base))
            for arm in role_core.ARMS:
                system = role_core.configure(deepcopy(base), arm)
                if role_core.counts(system) != counts[0]:
                    raise ValueError('Unequal capacity')
                models[seed,arm] = system
    write_json(out / 'parameters.json', counts)

    def train(key):
        t = time.monotonic()
        report = query_core.fit(models[key], data['train'], 'paired')
        report['seconds'] = time.monotonic()-t
        print('Sealed', key, report['seconds'], flush=True)
        return report

    with ThreadPoolExecutor(plan['workers']) as pool:
        training = {f'{seed}-{arm}': report for (seed,arm),report in zip(models,pool.map(train,models),strict=True)}
    write_json(out / 'training.json', training)

    def evaluate(key):
        system = models[key]
        expected = training[f'{key[0]}-{key[1]}']['weights']
        if weight_hash(system) != expected:
            raise ValueError('Seal mismatch')
        result = role_core.predict(system, data['test'])
        if weight_hash(system) != expected:
            raise ValueError('Evaluation changed weights')
        return result

    predictions = [{} for _ in range(3)]
    with ThreadPoolExecutor(plan['workers']) as pool:
        for (seed,arm),result in zip(models,pool.map(evaluate,models),strict=True):
            predictions[seed][arm] = result
    write_json(out / 'predictions.json', predictions)
    write_json(out / 'summary.json', role_stats.summarize(data['test'], predictions))
    elapsed = time.monotonic()-start
    if elapsed >= plan['seconds']:
        raise TimeoutError
    write_json(out / 'complete.json', dict(plan=digest(PLAN), seconds=elapsed, python=platform.python_version(),
               torch=str(torch.__version__), source=subprocess.check_output(
                   ['git','-C',ROOT,'rev-parse','HEAD'], text=True).strip(),
               files={p.name: digest(p) for p in out.glob('*.json')}))


if __name__ == '__main__':
    main()
