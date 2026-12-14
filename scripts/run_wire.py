"""13C2 CPU factorial study; independently trained native reference endpoints."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import platform
import resource
import subprocess
import time

import torch
from torch.utils.flop_counter import FlopCounterMode
from trashpanda.cognition.artifacts import write_json
from trashpanda.cognition.training import weight_hash
from trashpanda.provenance.core import canonical_bytes, sha256_bytes
from trashpanda.train import seed_everything
from scripts import run_capacity, wire_model as wm, wire_data, wire_stats
from scripts.run_fidelity import digest

ROOT = run_capacity.ROOT
PLAN = run_capacity.PLAN.parent.parent / 'interface-width/plan.json'


def manifest(dataset):
    roles = run_capacity.run_roles
    for path in (roles.run_query.run_slots.PLAN, roles.run_query.PLAN, roles.PLAN, run_capacity.PLAN):
        parent = json.loads(path.read_bytes())
        if any(digest(ROOT / name) != expected for name,expected in parent['files'].items()):
            raise ValueError('Historical source mismatch')
    sources = [run_capacity.PLAN, ROOT / 'docs/experiments/cognition-interface-width.md',
               *(ROOT / f'scripts/{name}.py' for name in ('wire_data','wire_model','wire_stats','run_wire'))]
    return dict(study='COG-EXP-013C2.v1',files={str(p.relative_to(ROOT)):digest(p) for p in sources},
                datasets={k:sha256_bytes(canonical_bytes(v)) for k,v in dataset.items()},
                widths=list(wm.WIDTHS),internal=512,updates=800,batch=8,seconds=7200,device='cpu',workers=2)


def execute(dataset,plan,out):
    endpoints, calibration, models, training = {}, {}, {}, {}
    for seed, batches in enumerate(dataset['train']):
        for width in wm.WIDTHS:
            a,d,m = wm.endpoints(seed,width,batches,dataset['calibration'])
            if not (m['exact'] >= .99 and m['classifier']==m['decoded']==18 and .98 <= m['rms'] <= 1.02):
                raise ValueError('Uncalibrated endpoint')
            endpoints[seed,width] = a,d
            calibration[f'{seed}-{width}'] = m
            print('Calibrated',seed,width,m['exact'],flush=True)
        for iw in wm.WIDTHS:
            for ow in wm.WIDTHS:
                models[seed,iw,ow] = wm.Reader(seed,iw,ow)
    write_json(out / 'calibration.json',calibration)
    flops = {}
    for _,iw,ow in list(models)[:4]:
        probe = deepcopy(models[0,iw,ow])
        with FlopCounterMode(display=False) as counter:
            probe.loss(endpoints[0,iw][0],endpoints[0,ow][0],wm.flatten(dataset['train'][0][0])).backward()
        flops[f'{iw}-{ow}'] = counter.get_total_flops()
        del probe

    def train(key):
        seed,iw,ow = key
        m = wm.fit(models[key],endpoints[seed,iw][0],endpoints[seed,ow][0],dataset['train'][seed])
        m['flops'] = flops[f'{iw}-{ow}']
        print('Sealed',key,m['seconds'],flush=True)
        return m

    with ThreadPoolExecutor(plan['workers']) as pool:
        for (s,i,o),report in zip(models,pool.map(train,models),strict=True):
            training[f'{s}-{i}-{o}'] = report
    write_json(out / 'training.json',training)

    def verify():
        for (s,w),(a,d) in endpoints.items():
            m = calibration[f'{s}-{w}']
            if weight_hash(a)!=m['anchor'] or weight_hash(d)!=m['decoder']:
                raise ValueError('Endpoint drift')
        for (s,i,o),model in models.items():
            if weight_hash(model)!=training[f'{s}-{i}-{o}']['weights']:
                raise ValueError('Core drift')

    def evaluate(key):
        s,i,o = key
        result = wm.predict(models[key],endpoints[s,i][0],*endpoints[s,o],dataset['test'])
        print('Evaluated',key,flush=True)
        return result

    verify()
    runs = [{} for _ in range(3)]
    with ThreadPoolExecutor(plan['workers']) as pool:
        for (s,i,o),rows in zip(models,pool.map(evaluate,models),strict=True):
            runs[s][f'{i}-{o}'] = rows
    verify()
    write_json(out / 'predictions.json',runs)
    write_json(out / 'summary.json',wire_stats.summarize(dataset['test'],runs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    start = time.monotonic()
    torch.set_num_threads(1)
    seed_everything(13200)
    plan = json.loads(PLAN.read_bytes())
    dataset = wire_data.generate()
    if manifest(dataset)!=plan or len(dataset['train'])!=3 or any(
            len(stream)!=plan['updates'] or any(len(b)*2!=plan['batch'] for b in stream)
            for stream in dataset['train']):
        raise ValueError('Frozen plan mismatch')
    out = args.output
    out.mkdir(parents=True,exist_ok=False)
    execute(dataset,plan,out)
    elapsed = time.monotonic()-start
    if elapsed >= plan['seconds']:
        raise TimeoutError
    write_json(out / 'complete.json',dict(plan=digest(PLAN),seconds=elapsed,python=platform.python_version(),
               torch=str(torch.__version__),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               source=subprocess.check_output(['git','-C',ROOT,'rev-parse','HEAD'],text=True).strip(),
               files={p.name:digest(p) for p in out.glob('*.json')}))


if __name__ == '__main__':
    main()
