"""Minimal independently trained encoder/decoder interchangeability study.

No memory, language generation, joint partner training, or test-set selection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from scripts.colab_drive_checkpoint import digest, publish, verify
from trashpanda.train import seed_everything

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ['scripts/interchangeable_bits.py', 'scripts/interchangeable_bits_pilot.py',
           'scripts/interchangeable_bits_summary.py', 'scripts/colab_drive_checkpoint.py',
           'src/trashpanda/train.py', 'src/trashpanda/bench/stats.py']


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.partial')
    temp.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def book(seed):
    rng = random.Random(seed)
    rows = rng.sample(range(16), 8)
    cols = rng.sample(range(16), 16)
    signs = [rng.choice((-1, 1)) for _ in cols]
    return [[signs[j] * (-1 if (r & c).bit_count() % 2 else 1) / 4
             for j, c in enumerate(cols)] for r in rows]


def anchors(basis):
    values = book(31)
    if basis == 'private':
        order = random.Random(43).sample(range(16), 16)
        values = [[row[k] * (-1 if j % 2 else 1) for j, k in enumerate(order)] for row in values]
    elif basis != 'shared':
        raise ValueError('Unknown interface basis')
    return values


def contract(basis):
    return dict(schema='interchangeable-bits.wire.v1', slots=2, width=16,
                dtype='float32', semantics='ordered pair of values 0..7',
                anchor_sha256=identity(anchors(basis)))


def compatible(encoder, decoder):
    if encoder['role'] != 'encoder' or decoder['role'] != 'decoder':
        raise ValueError('Incorrect component roles')
    if contract(encoder['basis']) != contract(decoder['basis']):
        raise ValueError('Incompatible semantic interface, despite matching tensor shape')


def specs():
    result = []
    for role, offset in [('encoder', 0), ('decoder', 100)]:
        for i, width in enumerate([64, 32, 48, 80, 96]):
            result.append(dict(id=('E' if role == 'encoder' else 'D') + str(i), role=role,
                               width=width, seed=offset + i, basis='shared'))
        result.append(dict(id=('E' if role == 'encoder' else 'D') + 'private', role=role,
                           width=64, seed=900 + offset, basis='private'))
    return result


def make_data(role, seed, count, basis='shared'):
    """All 64 semantic pairs are permitted; splits differ in independently drawn noise.

    Integer RNG and dyadic noise avoid platform-dependent Gaussian generation.
    Encoder targets are anchors only; decoder inputs never use a learned encoder.
    """
    if role not in ('encoder', 'decoder', 'test') or type(count) is not int or count < 1:
        raise ValueError('Explicit role and positive example count required')
    rng = random.Random(seed)
    sensory, semantic = book(17), anchors(basis)
    inputs, targets, labels, values = [], [], [], []
    for i in range(count):
        label = i % 3  # balanced less/equal/greater, before deterministic shuffling
        a, b = sorted(rng.sample(range(8), 2)) if label != 1 else (rng.randrange(8),) * 2
        if label == 2:
            a, b = b, a
        pair = [a, b]
        if role == 'decoder':
            x = [[v + sum(rng.randrange(-2, 3) for _ in range(2)) / 64
                  for v in semantic[k]] for k in pair]
        else:
            x = [[v + sum(rng.randrange(-3, 4) for _ in range(4)) / 64
                  for v in sensory[k]] for k in pair]
        inputs.append(x)
        targets.append([semantic[k] for k in pair])
        labels.append(label)
        values.append(pair)
    order = list(range(count))
    rng.shuffle(order)
    return dict(x=torch.tensor([inputs[i] for i in order], dtype=torch.float32),
                z=torch.tensor([targets[i] for i in order], dtype=torch.float32),
                y=torch.tensor([labels[i] for i in order], dtype=torch.long),
                values=torch.tensor([values[i] for i in order], dtype=torch.long))


def data_digest(data):
    return identity({k: hashlib.sha256(v.contiguous().numpy().tobytes()).hexdigest()
                     for k, v in sorted(data.items())})


def model(spec, device):
    seed_everything(spec['seed'])
    width = spec['width']
    layers = [nn.Linear(16 if spec['role'] == 'encoder' else 32, width), nn.Tanh(),
              nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 16 if spec['role'] == 'encoder' else 3)]
    if spec['role'] == 'decoder':
        layers.insert(0, nn.Flatten(start_dim=1))
    return nn.Sequential(*layers).to(device)


def cpu_state(net):
    return {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}


def weight_hash(state):
    return identity({k: hashlib.sha256(v.contiguous().cpu().numpy().tobytes()).hexdigest()
                     for k, v in sorted(state.items())})


def loss(net, data, role, indices=None):
    x = data['x'] if indices is None else data['x'][indices]
    target = data['z' if role == 'encoder' else 'y']
    if indices is not None:
        target = target[indices]
    prediction = net(x)
    return F.mse_loss(prediction, target) if role == 'encoder' else F.cross_entropy(prediction, target)


def sync(device):
    if device == 'cuda':
        torch.cuda.synchronize()


def train_part(spec, train, validation, cfg, device='cpu', resume=None, until=None,
               checkpoint=None, deadline=None):
    net = model(spec, device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=cfg['lr'], weight_decay=0.)
    state = dict(step=0, best_step=0, best_loss=None, best=None, elapsed=0., spec=spec)
    if resume is not None:
        if resume['spec'] != spec:
            raise ValueError('Recovery component identity differs')
        net.load_state_dict(resume['current'])
        optimizer.load_state_dict(resume['optimizer'])
        state = {k: resume[k] for k in state}
    train = {k: v.to(device) for k, v in train.items()}
    validation = {k: v.to(device) for k, v in validation.items()}
    stop = cfg['steps'][spec['role']] if until is None else until
    sync(device)
    started = time.perf_counter()
    for step in range(state['step'] + 1, stop + 1):
        if deadline is not None and time.time() + 90 >= deadline:
            raise TimeoutError('Budget reached; retain last verified optimizer boundary')
        rng = random.Random(spec['seed'] * 1000003 + step)
        indices = torch.tensor([rng.randrange(len(train['x'])) for _ in range(cfg['batch'])], device=device)
        net.train()
        optimizer.zero_grad(set_to_none=True)
        objective = loss(net, train, spec['role'], indices)
        objective.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.)
        optimizer.step()
        state['step'] = step
        if step % cfg['validate_every'] == 0 or step == stop:
            net.eval()
            with torch.no_grad():
                score = float(loss(net, validation, spec['role']))
            if state['best_loss'] is None or score < state['best_loss']:
                state.update(best_loss=score, best_step=step, best=cpu_state(net))
            sync(device)
            state['elapsed'] += time.perf_counter() - started
            if checkpoint is not None:
                checkpoint(dict(state, current=cpu_state(net), optimizer=optimizer.state_dict()))
            sync(device)
            started = time.perf_counter()
    return dict(state, current=cpu_state(net), optimizer=optimizer.state_dict())


def freeze(output):
    cfg = dict(schema='interchangeable-bits.plan.v1', training=dict(lr=.003, batch=128,
               steps=dict(encoder=800, decoder=1200), validate_every=100),
               train_examples=2048, validation_examples=512, test_examples=4096, test_seed=88001,
               components=specs(), gpu='Tesla T4', torch='2.14.1+cu130', budget_seconds=14400,
               reference='E0/D0', primary='one-component replacement of E0/D0; report deltas, no quality pass threshold',
               shared_interface=contract('shared'), private_interface=contract('private'),
               task=dict(name='compare two values', values=list(range(8)), labels=['less', 'equal', 'greater'],
                         class_sampling='balanced', sensory_codebook_sha256=identity(book(17)),
                         test_scope='fresh noisy instances; all semantic pairs may occur in training'),
               noise=dict(sensory='sum of 4 integer uniforms [-3,3] divided by64',
                          decoder_training='sum of 2 integer uniforms [-2,2] divided by64'),
               selection='independent validation loss only; earliest tie; no partner outputs or task-test selection',
               timing=dict(batch=128, warmups=2, trials=7, statistic='median; same-device forward only'),
               uncertainty=dict(bootstrap_seed=0, draws=1000, unit='whole test instance',
                                interpretation='pointwise descriptive; pairings share trained components'),
               source_files={p: digest(ROOT / p) for p in SOURCES})
    hashes = {}
    for spec in cfg['components']:
        for split, offset, n in [('train', 10000, cfg['train_examples']), ('validation', 20000, cfg['validation_examples'])]:
            hashes[spec['id'] + '/' + split] = data_digest(make_data(spec['role'], spec['seed'] + offset, n, spec['basis']))
    hashes['test'] = data_digest(make_data('test', cfg['test_seed'], cfg['test_examples']))
    cfg['data_hashes'] = hashes
    write(output, cfg)
    print('FROZEN_PLAN', str(output), digest(Path(output)), flush=True)


def check(plan, path, sha, device):
    if digest(path) != sha:
        raise ValueError('Frozen plan bytes differ')
    for name, expected in plan['source_files'].items():
        if digest(ROOT / name) != expected:
            raise ValueError('Frozen source differs: ' + name)
    if device == 'cuda' and (torch.cuda.get_device_name(0) != plan['gpu'] or str(torch.__version__) != plan['torch']):
        raise ValueError('Frozen hardware/software differs')
    seed_everything(0)


def publish_json(path, dest, value):
    write(path, value)
    publish(path, digest(path), dest)


def restore(root, drive, spec, plan_id):
    latest = drive / spec['id'] / 'latest.json'
    if not latest.exists():
        return None
    verify(latest, digest(latest))
    record = read(latest)
    path = Path(record['checkpoint'])
    if path.parent != latest.parent:
        raise ValueError('Invalid recovery path')
    verify(path, record['sha256'])
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state['plan'] != plan_id or state['spec'] != spec:
        raise ValueError('Recovery plan/component differs')
    return state


def evaluate(plan, states, device):
    data = make_data('test', plan['test_seed'], plan['test_examples'])
    if data_digest(data) != plan['data_hashes']['test']:
        raise ValueError('Test identity differs')
    nets, metadata = {}, {}
    for spec in plan['components']:
        net = model(spec, device)
        state = states[spec['id']]
        net.load_state_dict(state['best'])
        net.eval()
        nets[spec['id']] = net
        linears = [m for m in net.modules() if isinstance(m, nn.Linear)]
        factor = 2 if spec['role'] == 'encoder' else 1
        metadata[spec['id']] = dict(spec=spec, contract=contract(spec['basis']),
            parameters=sum(p.numel() for p in net.parameters()), selected_update=state['best_step'],
            validation_loss=state['best_loss'], training_seconds=state['elapsed'],
            weight_sha256=weight_hash(state['best']),
            dense_forward_flops_per_example=factor * sum(2 * m.in_features * m.out_features for m in linears))
    x = data['x'].to(device)
    pairs = [(f'E{i}', f'D{j}', False) for i in range(5) for j in range(5)]
    pairs += [('Eprivate', 'Dprivate', False), ('Eprivate', 'D0', True), ('E0', 'Dprivate', True)]
    results = {}
    with torch.no_grad():
        for e, d, diagnostic in pairs:
            se, sd = metadata[e]['spec'], metadata[d]['spec']
            rejected = False
            try:
                compatible(se, sd)
            except ValueError:
                if not diagnostic:
                    raise
                rejected = True
            if diagnostic and not rejected:
                raise ValueError('Negative-control contract should be rejected')
            encoded = nets[e](x)
            prediction = nets[d](encoded).argmax(-1)
            # Same fixed batch across pairs; timings include both components.
            sample = x[:128]
            for _ in range(2):
                nets[d](nets[e](sample))
            times = []
            for _ in range(7):
                sync(device)
                start = time.perf_counter()
                nets[d](nets[e](sample))
                sync(device)
                times.append(time.perf_counter() - start)
            results[e + '/' + d] = dict(predictions=prediction.cpu().tolist(),
                rejected_by_contract=rejected, forced_diagnostic=diagnostic,
                latency_batch128_seconds=sorted(times)[len(times)//2], latency_samples=times,
                parameters=metadata[e]['parameters']+metadata[d]['parameters'],
                dense_forward_flops_per_example=metadata[e]['dense_forward_flops_per_example']+metadata[d]['dense_forward_flops_per_example'])
        reference_wire = nets['E0'](x)
        order = list(range(len(x)))
        random.Random(96001).shuffle(order)
        results['zero_message'] = dict(predictions=nets['D0'](torch.zeros_like(reference_wire)).argmax(-1).cpu().tolist())
        results['shuffled_message'] = dict(predictions=nets['D0'](reference_wire[order]).argmax(-1).cpu().tolist())
        sham = model(metadata['E0']['spec'], device)
        sham.load_state_dict(states['E0']['best'])
        if not torch.equal(sham(x), reference_wire):
            raise ValueError('Reloading an unchanged component changed its output')
    return dict(schema='interchangeable-bits.results.v1', plan=identity(plan),
        test_hash=plan['data_hashes']['test'], labels=data['y'].tolist(), values=data['values'].tolist(),
        components=metadata, pairs=results, wire_bytes_per_example=2*16*4,
        sham_reload_exact=True, hardware=dict(gpu=torch.cuda.get_device_name(0) if device=='cuda' else 'CPU',
        torch=str(torch.__version__), python=platform.python_version(), cuda=torch.version.cuda,
        deterministic=torch.are_deterministic_algorithms_enabled(),
        warn_only=torch.is_deterministic_algorithms_warn_only_enabled()), limitations=['Engineered shared semantic anchors; not arbitrary pretrained models.',
        'All semantic value pairs occur in training; held-out inputs are fresh noisy instances, not new reasoning tasks.',
        'Five different implementations per role, not 25 independent training replications.',
        'Latency is same-device batched forward time, not network or text generation latency.',
        'FLOPs count dense multiply-adds only; activations, optimizer and I/O excluded.'])


def run(args):
    plan = read(args.plan)
    check(plan, args.plan, args.plan_sha256, args.device)
    if not time.time()+180 < args.deadline <= time.time()+plan['budget_seconds']:
        raise ValueError('Invalid bounded deadline')
    if args.device == 'cuda' and not Path('/content/drive/MyDrive').is_dir():
        raise ValueError('Mounted Drive is required')
    verify(args.pilot, digest(args.pilot))
    pilot = read(args.pilot)
    if (pilot.get('status') != 'cuda_drive_resume_verified' or pilot.get('plan') != identity(plan)
            or pilot.get('research_result') is not False or pilot.get('deterministic') is not True
            or pilot.get('warn_only') is not False or pilot.get('gpu') != plan['gpu']
            or pilot.get('torch') != plan['torch']):
        raise ValueError('Compatible verified strict CUDA/Drive pilot required')
    estimate = sum(pilot['timing'][s['role']]['elapsed'] / 100 * plan['training']['steps'][s['role']]
                   for s in plan['components']) * 3 + 2400 + 900
    if not 0 < estimate < args.deadline - time.time() - 180:
        raise ValueError('Conservative complete-study estimate does not fit remaining budget')
    print('ESTIMATED_COMPLETE_STUDY_SECONDS', estimate, flush=True)
    args.root.mkdir(parents=True, exist_ok=True)
    args.drive.mkdir(parents=True, exist_ok=True)
    states = {}
    for spec in plan['components']:
        train = make_data(spec['role'], spec['seed']+10000, plan['train_examples'], spec['basis'])
        val = make_data(spec['role'], spec['seed']+20000, plan['validation_examples'], spec['basis'])
        for name, data in [('train', train), ('validation', val)]:
            if data_digest(data) != plan['data_hashes'][spec['id']+'/'+name]:
                raise ValueError('Frozen data differs')
        state = restore(args.root, args.drive, spec, identity(plan))
        if state is None or state['step'] < plan['training']['steps'][spec['role']]:
            def checkpoint(value, spec=spec):
                value['plan'] = identity(plan)
                local = args.root / spec['id'] / f'step-{value["step"]:06d}.pt'
                local.parent.mkdir(parents=True, exist_ok=True)
                torch.save(value, local)
                dest = args.drive / spec['id'] / local.name
                receipt = publish(local, digest(local), dest)
                publish_json(local.parent/'latest.json', dest.parent/'latest.json',
                             dict(checkpoint=str(dest), sha256=receipt['sha256'], step=value['step']))
                for old in sorted(dest.parent.glob('step-*.pt'))[:-2]:
                    old.unlink()
                    old.with_suffix('.pt.receipt.json').unlink(missing_ok=True)
                print('DURABLE', spec['id'], value['step'], value['best_loss'], flush=True)
            state = train_part(spec, train, val, plan['training'], args.device, state,
                               checkpoint=checkpoint, deadline=args.deadline)
        states[spec['id']] = state
    if time.time()+180 >= args.deadline:
        raise TimeoutError('All components durable; evaluation requires more authorized time')
    result = evaluate(plan, states, args.device)
    publish_json(args.root/'results.json', args.drive/'results.json', result)
    publish_json(args.root/'complete.json', args.drive/'complete.json',
                 dict(status='complete', plan=identity(plan), results_sha256=digest(args.root/'results.json')))
    print('COMPLETE', digest(args.root/'results.json'), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('freeze')
    p.add_argument('--output', type=Path, required=True)
    p = sub.add_parser('run')
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--plan-sha256', required=True)
    p.add_argument('--pilot', type=Path, required=True)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--drive', type=Path, required=True)
    p.add_argument('--deadline', type=float, required=True)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    args = parser.parse_args()
    if args.command == 'freeze':
        freeze(args.output)
    else:
        run(args)


if __name__ == '__main__':
    main()
