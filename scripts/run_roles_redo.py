"""Fresh 13B paired fits; synchronized validation and one gated evaluation."""
import argparse
from dataclasses import replace
import sys
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import platform
from statistics import mean
import subprocess
from tempfile import TemporaryDirectory
import time

import torch
from trashpanda.cognition import data, tasks
from trashpanda.cognition.artifacts import write_json
from trashpanda.cognition.config import resolve
from trashpanda.cognition.training import System, objective, weight_hash
from scripts import query_core, role_core, role_stats

SEEDS = range(13100, 13103)
INTERVAL, CAP = 250, 10000
POSITIONS = [i + bank for bank in (0, 16) for i in range(7)]
MODULES = ('anchor.input_projection', 'anchor.answer_projection', 'anchor.answer_head',
           'core', 'core_heads', 'decoder_en')


def vocabulary():
    with TemporaryDirectory() as tmp:
        folder = Path(tmp) / 'data'
        data.prepare(folder, resolve('latent-core-research'))
        return json.loads((folder / 'tokenizers.json').read_bytes())


def fresh(seed, vocab, device="cpu"):
    torch.manual_seed(seed)
    base = System(resolve('latent-core-research', {'seed': seed}), vocab).requires_grad_(False)
    initial = weight_hash(base)
    for arm in role_core.ARMS:
        model = role_core.configure(deepcopy(base), arm)
        model.config = replace(model.config, device=device)
        model.to(device)
        for name in MODULES:
            model.get_submodule(name).requires_grad_(True)
        if weight_hash(model) != initial:
            raise ValueError('Unmatched initial tensors')
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=model.config.lr, weight_decay=model.config.weight_decay)
        yield f'{seed}-{arm}', (model, opt, params, initial)


def rows(batch):
    result = [query_core.row(t, i) for i, t in enumerate(query_core.schedule(batch, 'paired'))]
    for i in (6, 7, 10, 11):
        fields = result[i]['fields']
        if len(fields) != 6:
            raise ValueError('Expected two-hop group')
        fields.insert(5, (0,) * 6)
    return result


def loss(model, batch):
    return sum(objective(model, stage, batch, 8)[0] for stage in ('core', 'language.decoder.en')).mean()


def update(model, opt, params, batch, audit=False):
    opt.zero_grad(set_to_none=True)
    value = loss(model, batch)
    if not torch.isfinite(value):
        raise ValueError('Nonfinite objective')
    value.backward()
    torch.nn.utils.clip_grad_norm_(params, model.config.grad_clip, error_if_nonfinite=True)
    if audit:
        probes = {name: max((p for p in model.get_submodule(name).parameters() if p.grad is not None),
                            key=lambda p: p.grad.abs().max().item()) for name in MODULES}
        pos = model.core.input_positions
        before = {k: p.detach().clone() for k, p in probes.items()}
        old_pos = pos.detach().clone()
        if (not all(p.grad.any() for p in probes.values()) or
                not pos.grad[POSITIONS].abs().sum(1).gt(0).all()):
            raise ValueError('Missing active gradient')
    opt.step()
    if audit and (any(torch.equal(before[k], p) for k, p in probes.items()) or
                  not (old_pos != pos).any(1)[POSITIONS].all()):
        raise ValueError('Missing active update')
    return value.item()


@torch.no_grad()
def validate(model, groups):
    model.eval()
    scores, losses = {}, []
    for group, pairs in groups.items():
        for i in range(0, len(pairs), 8):
            batch = [query_core.row(t, j) for j, t in enumerate(query_core.schedule(pairs[i:i+8], 'paired'))]
            losses.append(loss(model, batch).item())
        predictions = query_core.predict(model.requires_grad_(False), pairs)
        scores[group] = mean(pred == [tasks.execute(t)[0] for t in pair]
                             for pred, pair in zip(predictions, pairs, strict=True))
    if not torch.isfinite(torch.tensor(losses)).all():
        raise ValueError('Invalid validation loss')
    return dict(loss=mean(losses), both=scores)


def ready(curve):
    if len(curve) < 3:
        return False
    for key in curve[-1]:
        recent = [point[key] for point in curve[-3:]]
        losses = [p['loss'] for p in recent]
        if max(losses) - min(losses) > .05 or any(
                p['both'][g] < .99 for p in recent for g in ('variables', 'one')):
            return False
    return True


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_fit(path, fit, step, plan_hash):
    model, opt, _, initial = fit
    state = {k: model.get_submodule(k).state_dict() for k in MODULES}
    tmp = path.with_suffix('.tmp')
    torch.save(dict(step=step, model=state, optimizer=opt.state_dict(), initial=initial,
                    plan=plan_hash, arm=model.anchor.arm, weights=weight_hash(model),
                    rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()
                    if model.config.device == 'cuda' else None), tmp)
    tmp.replace(path)


def restore_fit(path, fit, step, plan_hash):
    model, opt, _, initial = fit
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if (checkpoint['step'], checkpoint['plan'], checkpoint['arm'], checkpoint['initial']) != (
            step, plan_hash, model.anchor.arm, initial):
        raise ValueError('Wrong recovery boundary')
    for name in MODULES:
        model.get_submodule(name).load_state_dict(checkpoint['model'][name])
    opt.load_state_dict(checkpoint['optimizer'])
    if (weight_hash(model) != checkpoint['weights'] or not opt.state or
            any(int(state['step']) != step for state in opt.state.values())):
        raise ValueError('Bad recovery state')
    torch.set_rng_state(checkpoint['rng'])
    if checkpoint['cuda_rng'] is not None:
        torch.cuda.set_rng_state(checkpoint['cuda_rng'])


def export(out, generation, stream):
    if not stream:
        return
    files = sorted(out.iterdir())
    manifest = {f.name: [f.stat().st_size, digest(f)] for f in files}
    print('BOUNDARY', generation, json.dumps(manifest), flush=True)
    for f in files:
        sys.stdout.buffer.write(f.read_bytes())
    sys.stdout.buffer.flush()
    if input() != f'verified {generation}':
        raise ValueError('Checkpoint not acknowledged')


def pilot(folder, vocab, device, stream):
    import random
    from scripts import role_data
    folder.mkdir()
    rng = random.Random(104)
    batch = rows([role_data.sample(rng, g, False) for g in role_data.GROUPS[:4] for _ in range(2)])
    _, fit = next(fresh(104, vocab, device))
    update(*fit[:3], batch, audit=True)
    path = folder / 'pilot.pt'
    save_fit(path, fit, 1, 'pilot')
    export(folder, 1, stream)
    update(*fit[:3], batch)
    expected = weight_hash(fit[0])
    _, restored = next(fresh(104, vocab, device))
    restore_fit(path, restored, 1, 'pilot')
    update(*restored[:3], batch)
    if expected != weight_hash(restored[0]):
        raise ValueError('Optimizer replay failed')
    print('Verified optimizer replay', expected, flush=True)


def resume_fits(folder, fits, plan):
    complete = json.loads((folder / 'complete.json').read_bytes())
    step = complete['step']
    if (complete['status'] != 'inconclusive' or not 0 < step < CAP or step % INTERVAL
            or set(complete['files']) != {'plan.json', 'curve.json', 'seals.json'}
            or any(digest(folder / name) != sha for name, sha in complete['files'].items())):
        raise ValueError('Invalid or already scored parent')
    parent = json.loads((folder / 'plan.json').read_bytes())
    for key in ('revision', 'seeds', 'splits', 'initial', 'inventory', 'cap', 'interval',
                'torch', 'device', 'gpu', 'cuda', 'vram'):
        if parent.get(key) != plan.get(key):
            raise ValueError('Recovery mismatch: ' + key)
    if parent['files']['scripts/redo_data.py'] != plan['files']['scripts/redo_data.py']:
        raise ValueError('Changed data generator')
    curve = json.loads((folder / 'curve.json').read_bytes())
    seals = json.loads((folder / 'seals.json').read_bytes())
    if (len(curve) * INTERVAL != step or set(seals) != set(fits) or
            any(set(point) != set(fits) or any(row['step'] != i * INTERVAL for row in point.values())
                for i, point in enumerate(curve, 1)) or ready(curve)):
        raise ValueError('Inconsistent validation history or already converged')
    for key, fit in fits.items():
        restore_fit(folder / f'{key}.pt', fit, step, complete['files']['plan.json'])
        if weight_hash(fit[0]) != seals[key]:
            raise ValueError('Recovery seal mismatch')
    plan['resume'] = dict(step=step, parent=digest(folder / 'complete.json'),
                          plan=complete['files']['plan.json'], prior_seconds=complete['seconds'])
    print('Restored all model and optimizer seals at', step, flush=True)
    return curve


def main():
    from scripts import redo_data
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--device', choices=['cpu', 'cuda'], required=True)
    parser.add_argument('--stream', action='store_true')
    parser.add_argument('--revision')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--seconds', type=int, default=7200)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    files = ['scripts/run_roles_redo.py', 'scripts/redo_data.py', 'docs/experiments/cognition-query-roles-redo.md']
    plan = dict(files={f: digest(Path(f)) for f in files}, torch=str(torch.__version__),
                python=platform.python_version(), hardware=platform.uname().machine,
                cpu=next((line.split(':')[-1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                          if line.startswith('model name')), 'unknown'),
                revision=args.revision or subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip(),
                seeds=list(SEEDS), cap=CAP, interval=INTERVAL, workers=1, device=args.device, seconds=args.seconds)
    if args.device == 'cuda':
        plan.update(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                    vram=torch.cuda.get_device_properties(0).total_memory)
    vocab = vocabulary()
    pilot(out.parent / (out.name + '-pilot'), vocab, args.device, args.stream)
    print('Generating disjoint splits', flush=True)
    splits = redo_data.generate()
    if len(splits['train']) != CAP:
        raise ValueError('Training budget mismatch')
    plan['splits'] = {name: data.identity(split) for name, split in splits.items()}
    fits = dict(item for seed in SEEDS for item in fresh(seed, vocab, args.device))
    plan['initial'] = {k: fit[3] for k, fit in fits.items()}
    plan['inventory'] = {k: sum(p.numel() for p in fits[next(iter(fits))][0].get_submodule(k).parameters())
                         for k in MODULES}
    curve = resume_fits(args.resume, fits, plan) if args.resume else []
    write_json(out / 'plan.json', plan)
    plan_hash = digest(out / 'plan.json')
    print('Initial identities', plan['initial'], flush=True)

    def block(key):
        model, opt, params, _ = fits[key]
        model.train()
        for p in params:
            p.requires_grad_(True)
        losses = []
        for i in range(end - INTERVAL, end):
            losses.append(update(model, opt, params, rows(splits['train'][i]), i == 0))
            if i == 0 or (i+1) % 50 == 0:
                print(key, i+1, 'train', mean(losses[-50:]), 'elapsed', time.monotonic()-start, flush=True)
        result = validate(model, splits['validation'])
        result.update(step=end, train=mean(losses), seconds=time.monotonic()-start)
        print(key, result, flush=True)
        return result

    last_block = 0
    for end in range((len(curve)+1)*INTERVAL, CAP+1, INTERVAL):
        tick = time.monotonic()
        curve.append({key: block(key) for key in fits})
        write_json(out / 'curve.json', curve)
        last_block = time.monotonic() - tick
        if ready(curve) or end == CAP or time.monotonic()-start + 1.3*last_block + 480 >= args.seconds:
            break
        if end % 2000 == 0:
            for key, fit in fits.items():
                save_fit(out / f'{key}.pt', fit, end, plan_hash)
            export(out, end, args.stream)
            if time.monotonic()-start + 1.3*last_block + 480 >= args.seconds:
                break
    for key, fit in fits.items():
        save_fit(out / f'{key}.pt', fit, end, plan_hash)
    seals = {k: weight_hash(v[0]) for k,v in fits.items()}
    write_json(out / 'seals.json', seals)
    passed = ready(curve)
    if passed and time.monotonic()-start + 420 < args.seconds:
        predictions = []
        for seed in SEEDS:
            run = {}
            for arm in role_core.ARMS:
                key = f'{seed}-{arm}'
                model = fits[key][0]
                if weight_hash(model) != seals[key]:
                    raise ValueError('Seal mismatch')
                run[arm] = role_core.predict(model, splits['test'])
                if weight_hash(model) != seals[key]:
                    raise ValueError('Evaluation changed weights')
            predictions.append(run)
        write_json(out / 'predictions.json', predictions)
        write_json(out / 'summary.json', role_stats.summarize(splits['test'], predictions))
    write_json(out / 'complete.json', dict(step=end, status='scored' if (out / 'summary.json').exists() else 'inconclusive',
               seconds=time.monotonic()-start, files={p.name: digest(p) for p in out.glob('*.json')}))
    export(out, end+1, args.stream)


if __name__ == '__main__':
    main()
