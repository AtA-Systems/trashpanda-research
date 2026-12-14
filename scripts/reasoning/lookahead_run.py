"""Freeze, fit and replay 10D against the exact 10C policies."""
import argparse
import json
import platform
import time
from pathlib import Path

import torch

from scripts import interchangeable_bits as bits
from scripts.reasoning import lookahead as study, planning, planning_run as parent, run
from scripts.swaps import run as engine

CEILING = 3600
PARENT = Path('reports/cognition/reasoning/planning')


def sources():
    files = parent.sources()
    for name in ('lookahead', 'lookahead_run', 'lookahead_stats'):
        path = f'scripts/reasoning/{name}.py'
        files[path] = bits.digest(bits.ROOT / path)
    return files


def config(seed):
    specs = study.specs(seed)
    inputs = {s['id']: {k: bits.data_digest(study.data(s, k)) for k in engine.SPLITS} for s in specs}
    test = None if seed == engine.PILOT else bits.data_digest(study.data(specs[0], 'test'))
    return dict(specs=specs, inputs=inputs, test=test)


def freeze():
    raw = bits.read(PARENT/'results.json')
    marker = bits.read(PARENT/'complete.json')
    if (bits.digest(PARENT/'results.json') != marker['results_sha256'] or marker['plan'] != raw['plan']
            or bits.identity(parent.freeze()) != raw['plan']):
        raise ValueError('10C provenance mismatch')
    runs = {str(i): config(i) for i in (engine.PILOT, *engine.SEEDS)}
    for row in raw['seeds']:
        cfg = runs[str(row['seed'])]
        cfg['weights'] = {k: v['sha256'] for k, v in row['components'].items()}
        cfg['reactive'] = {k: bits.identity(v) for k, v in row['predictions'].items()}
    return dict(study='lookahead', schema='lookahead.v1', parent=marker, runs=runs, source_files=sources(),
                gpu='Tesla T4', torch='2.14.1+cu130', shared_ceiling_seconds=CEILING,
                modes=list(study.MODES), splits=study.SIZES, selection='earliest minimum validation CE every 100',
                optimizer='AdamW batch 128 with replacement, wd 0, norm clip 1',
                primary='Clean two-step vs reactive: rescued and new failures per frozen policy',
                diagnostics='one-step, exact dynamics, episode retry, shocks, optimality, held-out transitions')


def policies(directory, plan, seed, device):
    # Accept a restored payload or the immutable filesystem format of planning_run.
    key = f'seed-{seed}'
    path = directory / (key + '.pt')
    payload = path.read_bytes() if path.exists() else engine.Artifacts(directory).get(key)
    states = engine.unpack(payload, plan['parent']['plan'], seed)
    policies = {}
    for spec in planning.specs(seed):
        arm = spec['id']
        weights = states[arm]['current']
        if bits.weight_hash(weights) != plan['runs'][str(seed)]['weights'][arm]:
            raise ValueError('Wrong 10C weights')
        net = planning.model(spec)
        net.load_state_dict(weights)
        policies[arm] = net.eval().to(device)
    return policies


@torch.no_grad()
def score(plan, seed, state, directory, device):
    cfg = plan['runs'][str(seed)]
    spec, = cfg['specs']
    if (state['step'] != spec['steps'] or len(state['history'])*100 != state['step']
            or state['best_step'] != (state['history'].index(min(state['history']))+1)*100
            or bits.data_digest(study.data(spec, 'test')) != cfg['test']):
        raise ValueError('Incomplete or changed predictor')
    predictor = engine.selected(study, spec, state, device)
    x, truth = study.transitions()
    shape = (planning.SIZE, planning.SIZE, study.TOOLS, 2)
    exact = truth.to(device).view(shape)
    # Only model outputs populate the learned table; exact values are controls only.
    learned = predictor(x.to(device)).argmax(2).view(shape)
    performance = {}
    for split in study.SIZES:
        batch = study.data(spec, split)
        prediction = learned.cpu()[tuple(batch['x'].unbind(1))]
        performance[split] = int((prediction == batch['y']).all(1).sum())
    info = dict(selected=state['best_step'], validation=state['history'], seconds=state['seconds'],
                parameters=sum(p.numel() for p in predictor.parameters()), sha256=bits.weight_hash(state['best']),
                correct=performance, forecast=learned.flatten(0, 2).tolist())
    cases = planning.worlds(seed, 'test')['x'].to(device)
    actions, hashes = {}, {}
    for arm, net in policies(directory, plan, seed, device).items():
        for mode in study.MODES:
            table = exact if mode.startswith('exact') else learned if mode in ('one', 'two') else None
            for shock in (False, True):
                key = f'{arm}/{mode}' + ('_shock' if shock else '')
                policy = study.Filter(net, mode, table)
                _, _, logs = planning.rollout(policy, cases, shock, record=True)
                full = [''.join(parent.ALPHABET[v] for event in log for v in event) for log in logs]
                hashes[key] = bits.identity(full)
                actions[key] = [trace[::3] for trace in full]
                if mode == 'reactive' and hashes[key] != cfg['reactive'][arm + ('_shock' if shock else '')]:
                    raise ValueError('10C trajectory mismatch')
    return dict(seed=seed, predictor=info, predictions=actions, trace_hashes=hashes)


def research(plan, store, hardware, deadline, directory):
    pid = bits.identity(plan)
    raw = store.get('results')
    if raw is None:
        checkpoints = {}
        for seed in engine.SEEDS:
            key = f'seed-{seed}'
            blob = store.get(key)
            if blob is None:
                states = run.train_replicate(study, plan['runs'][str(seed)], deadline, 'cuda')
                blob = engine.pack(dict(seed=seed, plan=pid, states=states))
                store.put(key, blob)
            checkpoints[seed] = engine.unpack(blob, pid, seed)['predictor']
        rows = [score(plan, i, checkpoints[i], directory, 'cuda') for i in engine.SEEDS]
        raw = engine.encode(dict(study='lookahead', plan=pid, hardware=hardware, seeds=rows))
        store.put('results', raw)
    if json.loads(raw)['plan'] != pid:
        raise ValueError('Results plan mismatch')
    marker = engine.encode(dict(status='complete', plan=pid, results_sha256=bits.identity(json.loads(raw))))
    if store.get('complete') is None:
        store.put('complete', marker)
    elif store.get('complete') != marker:
        raise ValueError('Completion receipt mismatch')


def execute(plan, phase, store, deadline, parents):
    if not 120 < deadline-time.time() <= CEILING:
        raise ValueError('Invalid deadline')
    bits.seed_everything(0)
    hardware = dict(gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__), cuda=torch.version.cuda,
                    python=platform.python_version(), vram=torch.cuda.get_device_properties(0).total_memory,
                    deterministic=torch.are_deterministic_algorithms_enabled(),
                    warn_only=torch.is_deterministic_algorithms_warn_only_enabled())
    if (plan['source_files'] != sources() or plan['shared_ceiling_seconds'] != CEILING
            or hardware['gpu'] != plan['gpu'] or hardware['torch'] != plan['torch']
            or not hardware['deterministic'] or hardware['warn_only']):
        raise ValueError('Hardware, source or budget mismatch')
    seed = engine.PILOT
    cfg = plan['runs'][str(seed)]
    pid = bits.identity(plan)
    pilot = engine.encode(dict(status='verified', plan=pid, seed=seed, hardware=hardware,
                               study='lookahead', models=sorted(cfg['inputs'])))
    if phase == 'initial':
        if store.get('boundary') is None:
            states = engine.train(study, cfg, 'cuda', deadline, phase)
            store.put('boundary', engine.pack(dict(plan=pid, seed=seed, states=states)))
    elif phase == 'resume':
        saved = engine.unpack(store.get('boundary'), pid, seed)
        engine.train(study, cfg, 'cuda', deadline, phase, saved)
        store.put('pilot', pilot)
    elif phase == 'research':
        if store.get('pilot') != pilot:
            raise ValueError('Missing recovery check')
        research(plan, store, hardware, deadline, parents)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['freeze', 'initial', 'resume', 'research'])
    parser.add_argument('study', choices=['lookahead'])
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--sha256')
    parser.add_argument('--deadline', type=float)
    parser.add_argument('--directory', type=Path)
    parser.add_argument('--parents', type=Path, default=Path('parents'))
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.phase == 'freeze':
        args.plan.parent.mkdir(parents=True, exist_ok=True)
        with args.plan.open('xb') as stream:
            stream.write(engine.encode(freeze()))
        print(bits.digest(args.plan))
        return
    if args.deadline is None or bits.digest(args.plan) != args.sha256:
        parser.error('Supply plan digest and shared deadline')
    store = engine.Artifacts(args.directory)
    execute(bits.read(args.plan), args.phase, store, args.deadline, args.parents)
    if args.directory and args.phase == 'research':
        for key in ('pilot', 'results', 'complete'):
            (args.directory / (key + '.json')).write_bytes(store.get(key))


if __name__ == '__main__':
    main()
