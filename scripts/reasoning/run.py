"""Freeze and execute one encoder → core → decoder experiment (7–11)."""
import argparse
import hashlib
import io
import sys
import json
import platform
import time
from pathlib import Path

import torch

from scripts import interchangeable_bits as bits
from scripts.reasoning import routes, stats, tools
from scripts.swaps import run as engine

STUDIES = ('isolation', 'modalities', 'upgrade', 'tools', 'monolith')
CEILING = 4 * 3600


def experiment(name):
    if name not in STUDIES:
        raise ValueError('Unknown study')
    return tools if name == 'tools' else routes.Routes(name)


def sources():
    paths = ['scripts/reasoning/' + name + '.py' for name in ('run', 'routes', 'codecs', 'tools', 'stats')]
    paths.extend(['scripts/swaps/run.py', 'scripts/swaps/summary.py', 'scripts/interchangeable_bits.py',
                  'scripts/interchangeable_bits_store.py', 'src/trashpanda/train.py'])
    return {name: bits.digest(bits.ROOT / name) for name in paths}


def freeze(name):
    study = experiment(name)
    runs = {}
    for seed in (engine.PILOT, *engine.SEEDS):
        specs = study.specs(seed)
        hashes = {s['id']: {split: bits.data_digest(study.data(s, split)) for split in engine.SPLITS}
                  for s in specs}
        if len(specs) != len(hashes):
            raise ValueError('Duplicate component')
        runs[str(seed)] = dict(specs=specs, inputs=hashes,
                               test=None if seed == engine.PILOT else bits.data_digest(study.test_data(seed)))
    return dict(schema='reasoning.v1', study=name, design=study.DESIGN, reference=study.REFERENCE,
                gpu='Tesla T4', torch='2.14.1+cu130', shared_ceiling_seconds=CEILING,
                selection='minimum own validation loss every 100 steps, earliest tie',
                optimizer='AdamW wd 0, batch 128 with replacement, norm clip 1',
                pilot='seed 97 fresh-process 4 vs 2/save/2 rtol=1e-5 atol=1e-6',
                inference='paired accuracy delta vs reference, 4000 within-seed bootstrap draws',
                source_files=sources(), runs=runs)


def train_replicate(study, config, deadline, device):
    states = {}
    for spec in config['specs']:
        key = spec['id']
        inputs = engine.load_inputs(study, spec, config['inputs'][key], {}, device)
        bits.sync(device)
        if device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        state = engine.fit(study, spec, inputs, device, deadline)
        bits.sync(device)
        state['seconds'] = time.perf_counter() - start
        state['peak_allocated'] = torch.cuda.max_memory_allocated() if device == 'cuda' else None
        # Avoid accumulating previous optimizers on the accelerator.
        states[key] = torch.load(io.BytesIO(engine.pack(state)), map_location='cpu', weights_only=True)
        print('Trained', key, state['step'], file=sys.stderr, flush=True)
        del inputs, state
    return states


@torch.no_grad()
def trace_tools(seed, config, states, row, device):
    """Export actual predicted calls for independent replay, not just success indicators."""
    models = {s['id']: engine.selected(tools, s, states[s['id']], device) for s in config['specs']}
    test = engine.move(tools.test_data(seed), device)
    tokens = test['tokens']
    instruction = models['encoder'](tokens.flatten()).argmax(1).view_as(tokens)
    pred, actions = tools._rollout(models, instruction, test['table'])
    if pred.tolist() != row['predictions'][tools.REFERENCE]:
        raise ValueError('Tool rollout replay failed')
    row['calls'] = [action.tolist() for action in actions]
    row['returns'] = [tools.execute(action, test['table']).tolist() for action in actions]


def research(plan, store, hardware, deadline, device='cuda'):
    pid = bits.identity(plan)
    study = experiment(plan['study'])
    data = store.get('results')
    if data is None:
        checkpoints = []
        for seed in engine.SEEDS:
            key = f'seed-{seed}'
            blob = store.get(key)
            if blob is None:
                states = train_replicate(study, plan['runs'][str(seed)], deadline, device)
                blob = engine.pack(dict(seed=seed, plan=pid, states=states))
                store.put(key, blob)
            checkpoints.append(engine.unpack(blob, pid, seed))
        rows = []
        for seed, states in zip(engine.SEEDS, checkpoints, strict=True):
            config = plan['runs'][str(seed)]
            row = engine.evaluate(study, seed, config, states, device)
            for key, state in states.items():
                row['components'][key].update(seconds=state['seconds'], peak_allocated=state['peak_allocated'])
            if study is tools:
                trace_tools(seed, config, states, row, device)
            rows.append(row)
        data = engine.encode(dict(study=plan['study'], plan=pid, hardware=hardware, num_classes=10,
                                  reference=study.REFERENCE, groups=study.DESIGN['groups'], seeds=rows))
        stats.summarize(json.loads(data))
        store.put('results', data)
    if json.loads(data)['plan'] != pid:
        raise ValueError('Results belong to another plan')
    marker = engine.encode(dict(plan=pid, results_sha256=hashlib.sha256(data).hexdigest(), status='complete'))
    previous = store.get('complete')
    if previous is None:
        store.put('complete', marker)
    elif previous != marker:
        raise ValueError('Mismatched completion receipt')


def execute(plan, phase, store, deadline):
    if not 120 < deadline - time.time() <= CEILING:
        raise ValueError('Invalid shared deadline')
    bits.seed_everything(0)
    hardware = dict(gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__),
                    cuda=torch.version.cuda, python=platform.python_version(),
                    vram=torch.cuda.get_device_properties(0).total_memory,
                    deterministic=torch.are_deterministic_algorithms_enabled(),
                    warn_only=torch.is_deterministic_algorithms_warn_only_enabled())
    if (sources() != plan['source_files'] or hardware['gpu'] != plan['gpu']
            or hardware['torch'] != plan['torch'] or not hardware['deterministic']
            or hardware['warn_only'] or plan['shared_ceiling_seconds'] != CEILING):
        raise ValueError('Source, CUDA or budget mismatch')
    pid = bits.identity(plan)
    study = experiment(plan['study'])
    config = plan['runs'][str(engine.PILOT)]
    expected = engine.encode(dict(study=plan['study'], plan=pid, seed=engine.PILOT, hardware=hardware,
                                  models=sorted(config['inputs']), status='verified'))
    if phase == 'initial':
        if store.get('boundary') is None:
            states = engine.train(study, config, 'cuda', deadline, phase)
            store.put('boundary', engine.pack(dict(seed=engine.PILOT, plan=pid, states=states)))
    elif phase == 'resume':
        saved = engine.unpack(store.get('boundary'), pid, engine.PILOT)
        engine.train(study, config, 'cuda', deadline, phase, saved)
        store.put('pilot', expected)
    elif phase == 'research':
        if store.get('pilot') != expected:
            raise ValueError('Matching CUDA recovery pilot required')
        research(plan, store, hardware, deadline)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['freeze', 'initial', 'resume', 'research'])
    parser.add_argument('study', choices=STUDIES)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--sha256')
    parser.add_argument('--deadline', type=float)
    parser.add_argument('--directory', type=Path, help='durable filesystem instead of controller')
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.phase == 'freeze':
        if args.plan.exists():
            raise FileExistsError('Refuse to overwrite an existing plan')
        bits.write(args.plan, freeze(args.study))
        print(args.study, bits.digest(args.plan))
        return
    if bits.digest(args.plan) != args.sha256 or args.deadline is None:
        parser.error('Provide plan SHA-256 and absolute deadline')
    plan = bits.read(args.plan)
    if plan['study'] != args.study:
        parser.error('Study mismatch')
    store = engine.Artifacts(args.directory)
    execute(plan, args.phase, store, args.deadline)
    if args.phase == 'research' and args.directory:
        for key in ('pilot', 'results', 'complete'):
            (args.directory / (key + '.json')).write_bytes(store.get(key))


if __name__ == '__main__':
    main()
