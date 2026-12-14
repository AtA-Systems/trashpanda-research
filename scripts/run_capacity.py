"""13C CPU execution. Never expose the test set before all widths and budgets seal."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import platform
import resource
import subprocess
from tempfile import TemporaryDirectory
import time

import torch
from safetensors.torch import load_file, save_file
from trashpanda.cognition.artifacts import write_json
from trashpanda.cognition.training import weight_hash
from trashpanda.provenance.core import canonical_bytes, sha256_bytes
from trashpanda.train import seed_everything
from scripts import capacity_core as core, capacity_data as data, capacity_stats as stats, run_roles
from scripts.run_fidelity import restore, digest
from scripts.slot_probe import load_cpu

ROOT = run_roles.ROOT
PLAN = run_roles.PLAN.parent.parent / 'core-capacity/plan.json'
FLOPS = {'256':27724840960, '512':100523024384}


def manifest(dataset):
    for path in (run_roles.run_query.run_slots.PLAN, run_roles.run_query.PLAN, run_roles.PLAN):
        parent = json.loads(path.read_bytes())
        if any(digest(ROOT / name) != expected for name, expected in parent['files'].items()):
            raise ValueError('Historical source mismatch')
    sources = [run_roles.PLAN, ROOT / 'docs/experiments/cognition-core-capacity.md',
               *(ROOT / f'scripts/{name}.py' for name in ('capacity_data','capacity_core','capacity_stats','run_capacity'))]
    return dict(study='COG-EXP-013C.v1', checkpoints=parent['checkpoints'],
                files={str(p.relative_to(ROOT)):digest(p) for p in sources},
                datasets={k:sha256_bytes(canonical_bytes(v)) for k,v in dataset.items()},
                budgets={str(k):list(v) for k,v in stats.budgets(FLOPS).items()}, flops=FLOPS,
                batch=8, wire=256, seconds=7200, device='cpu', workers=2)


def execute(plan, dataset, paths, tmp, out):
    models, reports = {}, {}
    for seed, path in enumerate(paths):
        seed_everything(seed)
        base = load_cpu(path, plan['checkpoints'][seed])
        for width in core.WIDTHS:
            system = core.initialize(deepcopy(base),width,130300+seed)
            if core.endpoints(system) != core.endpoints(base) or system.config.wire.width != plan['wire']:
                raise ValueError('Changed endpoints')
            models[seed,width] = system
    for w in core.WIDTHS:
        probe = deepcopy(models[0,w])
        if core.count_flops(probe,dataset['train'][0][0]) != plan['flops'][str(w)]:
            raise ValueError('Compute calibration mismatch')
        del probe

    def train(key):
        seed, width = key
        system = models[key]
        initial = weight_hash(system)
        def save(i, model):
            for name in ('core','core_heads'):
                save_file(getattr(model,name).state_dict(),str(tmp/f'{seed}-{width}-{i}-{name}'))
            print('Sealed', seed,width,i,flush=True)
        report = core.fit(system,dataset['train'][seed],plan['budgets'][str(width)],save)
        report['initial'] = initial
        return report

    # Run the three longer jobs first so both workers remain occupied.
    order = sorted(models,key=lambda key:-key[1])
    with ThreadPoolExecutor(plan['workers']) as pool:
        for (seed,width),report in zip(order,pool.map(train,order),strict=True):
            reports[f'{seed}-{width}'] = report
    write_json(out / 'training.json',reports)

    def evaluate(key):
        seed,width = key
        system = models[key].eval().requires_grad_(False)
        result = {}
        for n in plan['budgets'][str(width)]:
            for name in ('core','core_heads'):
                getattr(system,name).load_state_dict(load_file(str(tmp/f'{seed}-{width}-{n}-{name}')))
            seal = reports[f'{seed}-{width}']['checkpoints'][str(n)]['weights']
            if weight_hash(system) != seal:
                raise ValueError('Checkpoint mismatch')
            result[f'{width}-{n}'] = core.predict(system,dataset['test'])
            if weight_hash(system) != seal:
                raise ValueError('Inference changed weights')
            print('Evaluated',seed,width,n,flush=True)
        return result

    runs = [{} for _ in range(3)]
    with ThreadPoolExecutor(plan['workers']) as pool:
        for (seed,width),result in zip(order,pool.map(evaluate,order),strict=True):
            runs[seed].update(result)
    write_json(out / 'predictions.json',runs)
    write_json(out / 'summary.json',stats.summarize(dataset['test'],runs,plan['flops']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('archives',type=Path,nargs=3)
    args = parser.parse_args()
    start = time.monotonic()
    torch.set_num_threads(1)
    plan = json.loads(PLAN.read_bytes())
    dataset = data.generate()
    if manifest(dataset) != plan or len(dataset['train']) != 3 or any(
            len(stream) != core.LONG or any(len(b)*2 != plan['batch'] for b in stream)
            for stream in dataset['train']):
        raise ValueError('Frozen plan mismatch')
    out = args.output
    out.mkdir(parents=True,exist_ok=False)
    with TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        paths = restore(args.archives,tmp,plan['checkpoints'])
        execute(plan,dataset,paths,tmp,out)
    elapsed = time.monotonic()-start
    if elapsed >= plan['seconds']:
        raise TimeoutError
    write_json(out / 'complete.json',dict(plan=digest(PLAN),seconds=elapsed,python=platform.python_version(),
               torch=str(torch.__version__), peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               source=subprocess.check_output(['git','-C',ROOT,'rev-parse','HEAD'],text=True).strip(),
               files={p.name:digest(p) for p in out.glob('*.json')}))


if __name__ == '__main__':
    main()
