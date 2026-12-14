"""Freeze or execute ONE swap experiment. See docs/experiments/swaps.md."""
import argparse
import hashlib
import importlib
import io
import json
import math
import os
import platform
import random
import sys
import time
from pathlib import Path

import torch

from scripts import interchangeable_bits as bits
from scripts import interchangeable_bits_store as stream
from scripts.swaps.summary import summarize

STUDIES = ('architecture', 'core', 'composition', 'learned')
SEEDS = (0, 1, 2)
PILOT = 97
SPLITS = ('train', 'validation')
BUDGET = 16 * 3600


def experiment(name):
    if name not in STUDIES:
        raise ValueError('Unknown experiment')
    return importlib.import_module('scripts.swaps.' + name)


def sources(name):
    paths = ['scripts/swaps/run.py', 'scripts/swaps/summary.py', f'scripts/swaps/{name}.py',
             'scripts/interchangeable_bits.py', 'scripts/interchangeable_bits_store.py',
             'src/trashpanda/train.py']
    return {path: bits.digest(bits.ROOT / path) for path in paths}


def freeze(name):
    study = experiment(name)
    runs = {}
    for seed in (PILOT, *SEEDS):
        specs = study.specs(seed)
        if len(set(s['id'] for s in specs)) != len(specs):
            raise ValueError('Duplicate model ID')
        hashes = {s['id']: {split: bits.data_digest(study.data(s, split)) for split in SPLITS}
                  for s in specs}
        runs[str(seed)] = dict(specs=specs, inputs=hashes,
                               test=None if seed == PILOT else bits.data_digest(study.test_data(seed)))
    return dict(schema='swaps.v1', study=name, reference=study.REFERENCE, design=study.DESIGN,
                gpu='Tesla T4', torch='2.14.1+cu130', shared_ceiling_seconds=BUDGET,
                optimizer='AdamW, no decay, norm clip 1, batch 128',
                selection='earliest lowest validation loss every 100 updates',
                pilot='seed 97: 4 versus 2/save/fresh-process/2; rtol=1e-5, atol=1e-6',
                source_files=sources(name), runs=runs)


class Artifacts:
    """Immutable single-writer files for reproduction, or a synchronous external controller."""
    def __init__(self, directory):
        self.directory = directory
        if directory:
            directory.mkdir(parents=True, exist_ok=True)

    def get(self, key):
        if not self.directory:
            return stream.get(key)
        path = self.directory / key
        if not path.exists():
            return None
        data = path.read_bytes()
        if hashlib.sha256(data[32:]).digest() != data[:32]:
            raise ValueError('Bad artifact digest')
        return data[32:]

    def put(self, key, data):
        if self.directory:
            path = self.directory / key
            if not path.exists():
                tmp = path.with_suffix('.tmp')
                with tmp.open('wb') as f:
                    f.write(hashlib.sha256(data).digest() + data)
                    f.flush()
                    os.fsync(f.fileno())
                tmp.replace(path)
            if self.get(key) != data:
                raise ValueError('Artifact conflict or failed read-back')
        else:
            stream.put(key, 1, data)
        print('Committed', key, len(data), file=sys.stderr, flush=True)


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def pack(value):
    buf = io.BytesIO()
    torch.save(value, buf)
    return buf.getvalue()


def unpack(data, plan_id, seed):
    value = torch.load(io.BytesIO(data), map_location='cpu', weights_only=True)
    if value['plan'] != plan_id or value['seed'] != seed:
        raise ValueError('Checkpoint identity mismatch')
    return value['states']


def move(batch, device):
    return {k: v.to(device) for k, v in batch.items()}


def load_inputs(study, spec, hashes, models, device):
    batches = []
    for split in SPLITS:
        batch = study.data(spec, split)
        if bits.data_digest(batch) != hashes[split]:
            raise ValueError('Frozen data mismatch')
        batch = move(batch, device)
        if hasattr(study, 'prepare'):
            batch = study.prepare(spec, batch, models)
        batches.append(batch)
    return batches


def fit(study, spec, batches, device, deadline, *, stop=None, resume=None):
    bits.seed_everything(spec['seed'])
    net = study.model(spec).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=spec['lr'], weight_decay=0.)
    train, valid = batches
    state = dict(step=0, best_step=0, history=[], best_loss=math.inf)
    if resume is not None:
        net.load_state_dict(resume['current'])
        optimizer.load_state_dict(resume['optimizer'])
        state = dict(resume, history=list(resume['history']))
    interval = 2 if stop is not None else 100
    for step in range(state['step'] + 1, (stop or spec['steps']) + 1):
        if time.time() >= deadline - 90:
            raise TimeoutError('Study budget reached; resume from last committed replicate')
        rng = random.Random(spec['seed'] * 1000003 + step)
        indices = torch.tensor([rng.randrange(len(train['x'])) for _ in range(128)], device=device)
        net.train()
        optimizer.zero_grad(set_to_none=True)
        objective = study.loss(spec, net(train['x'][indices]), train['y'][indices])
        objective.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        optimizer.step()
        if step % interval == 0:
            net.eval()
            with torch.no_grad():
                score = float(study.loss(spec, net(valid['x']), valid['y']))
            if not math.isfinite(score):
                raise ValueError('Non-finite validation loss')
            state['history'].append(score)
            if score < state['best_loss']:
                state.update(best=bits.cpu_state(net), best_step=step, best_loss=score)
            state['step'] = step
    return dict(state, current=bits.cpu_state(net), optimizer=optimizer.state_dict())


def selected(study, spec, state, device):
    net = study.model(spec).to(device)
    net.load_state_dict(state['best'])
    return net.eval().requires_grad_(False)


def train(study, run, device, deadline, phase, saved=None):
    models, states = {}, {}
    for spec in run['specs']:
        key = spec['id']
        batches = load_inputs(study, spec, run['inputs'][key], models, device)
        if phase == 'initial':
            state = fit(study, spec, batches, device, deadline, stop=4)
            half = fit(study, spec, batches, device, deadline, stop=2)
            states[key] = dict(half=half, full=state)
        elif phase == 'resume':
            state = fit(study, spec, batches, device, deadline, stop=4, resume=saved[key]['half'])
            # Compare CPU tensors to the uninterrupted reference, including all Adam moments.
            restored = torch.load(io.BytesIO(pack(state)), map_location='cpu', weights_only=True)
            torch.testing.assert_close(restored, saved[key]['full'], rtol=1e-5, atol=1e-6)
        else:
            state = fit(study, spec, batches, device, deadline)
            states[key] = state
            print('Trained', key, state['step'], file=sys.stderr, flush=True)
        models[key] = selected(study, spec, state, device)
    return states


@torch.no_grad()
def evaluate(study, seed, run, states, device):
    models, components = {}, {}
    for spec in run['specs']:
        key = spec['id']
        state = states[key]
        history = state['history']
        if (state['step'] != spec['steps'] or len(history) * 100 != state['step']
                or min(history) != state['best_loss']
                or (history.index(min(history)) + 1) * 100 != state['best_step']):
            raise ValueError('Incomplete or incorrectly selected model')
        models[key] = selected(study, spec, state, device)
        components[key] = dict(selected=state['best_step'], validation=history,
                               parameters=sum(p.numel() for p in models[key].parameters()),
                               sha256=bits.weight_hash(state['best']))
    test = study.test_data(seed)
    if bits.data_digest(test) != run['test']:
        raise ValueError('Frozen test data mismatch')
    predictions = study.evaluate(seed, models, move(test, device))
    return dict(seed=seed, components=components, labels=test['y'].tolist(),
                groups=test['group'].tolist() if 'group' in test else None,
                predictions={name: tensor.tolist() for name, tensor in predictions.items()})


def execute(plan, phase, storage, deadline):
    name = plan['study']
    study = experiment(name)
    pid = bits.identity(plan)
    device = 'cuda'
    bits.seed_everything(0)
    if not 120 < deadline - time.time() <= BUDGET:
        raise ValueError('Invalid shared deadline')
    if (plan['source_files'] != sources(name) or plan['gpu'] != torch.cuda.get_device_name(0)
            or plan['torch'] != str(torch.__version__) or plan['shared_ceiling_seconds'] != BUDGET
            or not torch.are_deterministic_algorithms_enabled()
            or torch.is_deterministic_algorithms_warn_only_enabled()):
        raise ValueError('Execution environment or source differs from frozen plan')
    hardware = dict(gpu=plan['gpu'], torch=plan['torch'], python=platform.python_version(),
                    cuda=torch.version.cuda, vram=torch.cuda.get_device_properties(0).total_memory,
                    deterministic=True, warn_only=False)
    pilot_run = plan['runs'][str(PILOT)]
    if phase == 'initial':
        if storage.get('boundary') is None:
            trained = train(study, pilot_run, device, deadline, phase)
            storage.put('boundary', pack(dict(plan=pid, seed=PILOT, states=trained)))
        return
    if phase == 'resume':
        if storage.get('pilot') is None:
            saved = unpack(storage.get('boundary'), pid, PILOT)
            train(study, pilot_run, device, deadline, phase, saved)
            storage.put('pilot', encode(dict(plan=pid, study=name, status='verified', seed=PILOT,
                                             hardware=hardware, models=sorted(saved))))
        return
    pilot = json.loads(storage.get('pilot'))
    if (pilot['plan'] != pid or pilot['status'] != 'verified' or pilot['hardware'] != hardware
            or pilot['models'] != sorted(s['id'] for s in pilot_run['specs'])):
        raise ValueError('Require a matching CUDA restart pilot')
    data = storage.get('results')
    if data is None:
        checkpoints = {}
        for seed in SEEDS:
            key = f'seed-{seed}'
            blob = storage.get(key)
            if blob is None:
                states = train(study, plan['runs'][str(seed)], device, deadline, phase)
                blob = pack(dict(plan=pid, seed=seed, states=states))
                storage.put(key, blob)
            checkpoints[seed] = unpack(blob, pid, seed)
        # No test predictions until all three independent training runs have been committed.
        rows = [evaluate(study, seed, plan['runs'][str(seed)], checkpoints[seed], device)
                for seed in SEEDS]
        data = encode(dict(study=name, plan=pid, hardware=hardware, reference=study.REFERENCE,
                           num_classes=9 if name == 'composition' else 3, seeds=rows))
        summarize(json.loads(data))  # Validate before immutable publication.
        storage.put('results', data)
    if json.loads(data)['plan'] != pid:
        raise ValueError('Results belong to another plan')
    marker = encode(dict(plan=pid, status='complete', results_sha256=hashlib.sha256(data).hexdigest()))
    old = storage.get('complete')
    if old is None:
        storage.put('complete', marker)
    elif old != marker:
        raise ValueError('Mismatched completion marker')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['freeze', 'initial', 'resume', 'research'])
    parser.add_argument('study', choices=STUDIES)
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--sha256')
    parser.add_argument('--deadline', type=float)
    parser.add_argument('--directory', type=Path, help='durable filesystem instead of stdio controller')
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.phase == 'freeze':
        if args.plan.exists():
            raise FileExistsError('Do not overwrite a frozen plan')
        bits.write(args.plan, freeze(args.study))
        print(args.study, bits.digest(args.plan))
        return
    if args.deadline is None or bits.digest(args.plan) != args.sha256:
        parser.error('Provide deadline and correct plan sha256')
    plan = bits.read(args.plan)
    if plan['study'] != args.study:
        parser.error('Wrong study plan')
    storage = Artifacts(args.directory)
    execute(plan, args.phase, storage, args.deadline)
    if args.directory and args.phase == 'research':
        for key in ('pilot', 'results', 'complete'):
            (args.directory / (key + '.json')).write_bytes(storage.get(key))


if __name__ == '__main__':
    main()
