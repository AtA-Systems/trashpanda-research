"""10C: freeze, recover, train and export full paired trajectories."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import torch

from scripts import interchangeable_bits as bits
from scripts.reasoning import planning as study, run
from scripts.swaps import run as engine

CEILING = 3600
ALPHABET = '0123456789abcdefghijklmnopqrstuv'


def sources():
    files = run.sources()
    for name in ('goal_worlds', 'planning', 'planning_run', 'planning_stats'):
        path = f'scripts/reasoning/{name}.py'
        files[path] = bits.digest(bits.ROOT / path)
    return files


def config(seed):
    specs = study.specs(seed)
    inputs = {s['id']: {k: bits.data_digest(study.data(s, k)) for k in engine.SPLITS} for s in specs}
    test = None if seed == engine.PILOT else bits.data_digest(study.worlds(seed, 'test'))
    return dict(specs=specs, inputs=inputs, test=test)


def freeze():
    return dict(schema='planning.v1', study='planning', design=study.DESIGN, reference='imitation',
                gpu='Tesla T4', torch='2.14.1+cu130', shared_ceiling_seconds=CEILING,
                primary='FINISH at goal, clean depths 5-8; RL and hybrid vs imitation',
                diagnostics='optimal calls, excess on successes, timeouts, wrong stops, first-return shock',
                selection='fixed last update; validation diagnostics only',
                optimizer='AdamW wd 0, batch 128 with replacement, norm clip 1',
                pilot='97: 4 vs 2/save/fresh process/2 rtol=1e-5 atol=1e-6',
                source_files=sources(), runs={str(i): config(i) for i in (engine.PILOT, *engine.SEEDS)})


def score(seed, cfg, states, device):
    test = study.worlds(seed, 'test')
    if bits.data_digest(test) != cfg['test']:
        raise ValueError('Test split changed')
    components, policies, predictions = {}, {}, {}
    for spec in cfg['specs']:
        name = spec['id']
        state = states[name]
        net = study.model(spec)
        net.load_state_dict(state['current'])
        if (state['step'] != spec['steps'] or net.updates.item() != state['step']
                or len(state['history'])*100 != state['step']):
            raise ValueError('Incomplete fit')
        policies[name] = net.to(device).eval()
        components[name] = dict(selected=state['step'], validation=state['history'], seconds=state['seconds'],
                                parameters=sum(p.numel() for p in net.parameters()),
                                peak_allocated=state['peak_allocated'], sha256=bits.weight_hash(state['current']))
    cases = test['x'].to(device)
    for name, policy in {**policies, 'oracle': 'oracle', 'greedy': 'greedy'}.items():
        for shock in (False, True):
            success, calls, logs = study.rollout(policy, cases, shock, record=True)
            if name == 'oracle' and (not success.all() or (not shock and not torch.equal(calls.cpu(), test['group']))):
                raise ValueError('Oracle failed')
            # Three base-32 digits per event bound the worst-case payload below 5 MiB.
            key = name + ('_shock' if shock else '')
            predictions[key] = [''.join(ALPHABET[v] for event in log for v in event) for log in logs]
    return dict(seed=seed, components=components, groups=test['group'].tolist(), predictions=predictions)


def research(plan, store, hardware, deadline):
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
            checkpoints[seed] = engine.unpack(blob, pid, seed)
        rows = [score(i, plan['runs'][str(i)], checkpoints[i], 'cuda') for i in engine.SEEDS]
        raw = engine.encode(dict(study='planning', plan=pid, hardware=hardware, seeds=rows))
        store.put('results', raw)
    if json.loads(raw)['plan'] != pid:
        raise ValueError('Results plan mismatch')
    marker = engine.encode(dict(status='complete', plan=pid, results_sha256=hashlib.sha256(raw).hexdigest()))
    if store.get('complete') is None:
        store.put('complete', marker)
    elif store.get('complete') != marker:
        raise ValueError('Completion receipt mismatch')


def execute(plan, phase, store, deadline):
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
                               study='planning', models=sorted(cfg['inputs'])))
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
        research(plan, store, hardware, deadline)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['freeze', 'initial', 'resume', 'research'])
    parser.add_argument('study', choices=['planning'])
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--sha256')
    parser.add_argument('--deadline', type=float)
    parser.add_argument('--directory', type=Path)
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
    execute(bits.read(args.plan), args.phase, store, args.deadline)
    if args.directory and args.phase == 'research':
        for key in ('pilot', 'results', 'complete'):
            (args.directory / (key + '.json')).write_bytes(store.get(key))


if __name__ == '__main__':
    main()
