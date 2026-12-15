"""COG-EXP-013D: independent terminal fits and one matched evaluation."""
import argparse
from dataclasses import asdict
import gzip
import json
import math
from pathlib import Path
import platform
import random
import time

import torch
from torch.nn import functional as F

from trashpanda.cognition import data, tasks
from trashpanda.cognition.artifacts import write_json
from trashpanda.cognition.language import TextDecoder, TextEncoder
from trashpanda.cognition.objectives import alignment, language_loss
from trashpanda.cognition.training import pad_fields, weight_hash
from scripts import d13_data as corpus, d13_eval, d13_stats, role_data, run_roles_redo as parent
from scripts.evaluate_roles_fixed import PARENT

ARCHIVE = Path('reports/cognition/query-roles-redo/10000')
PARTS = ('encoder_en', 'encoder_es', 'decoder_en', 'decoder_es')
INTERVAL = 250
BUDGET = {key: 5000 if key.startswith('encoder') else 1000 for key in PARTS}


def restore(folder, vocab, seed, device):
    if parent.digest(ARCHIVE/'complete.json') != PARENT:
        raise ValueError('Wrong reference receipt')
    files = json.loads((ARCHIVE/'complete.json').read_bytes())['files']
    if any(parent.digest(ARCHIVE/k) != v for k, v in files.items()):
        raise ValueError('Damaged reference metadata')
    initial = json.loads((ARCHIVE/'plan.json').read_bytes())['initial']
    seals = json.loads((ARCHIVE/'seals.json').read_bytes())
    for key, fit in parent.fresh(seed, vocab, device):
        if key == f'{seed}-separate':
            parent.restore_fit(folder/f'{key}.pt', fit, 10000, files['plan.json'])
            model = fit[0].eval().requires_grad_(False)
            if fit[3] != initial[key] or weight_hash(model) != seals[key]:
                raise ValueError('Parent seal mismatch')
            return model
    raise ValueError('Missing separate model')


def frozen(model):
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError('Reference must remain frozen')
    contract = dict(wire=asdict(model.config.wire), depth=8, layout=model.anchor.arm,
                    fields=tasks.FIELDS, answers=tasks.ANSWERS, bank_offsets=[0, 16],
                    tokenizer=model.decoder_en.tokenizer.identity, masks='nonpad/threshold0+argmax')
    return dict(weights=weight_hash(model), contract=data.identity(contract))


def make(model, key, seed):
    torch.manual_seed(seed)
    cls = TextEncoder if key.startswith('encoder') else TextDecoder
    part = cls(model.config, corpus.tokenizer(key[-2:])).to(model.config.device)
    opt = torch.optim.AdamW(part.parameters(), lr=.0003, weight_decay=.01)
    return part, opt


def draw(groups, seed, step):
    rng = random.Random(seed * 10000 + step)
    return [rng.choice(q) for group in role_data.GROUPS[:4] for q in rng.sample(groups[group], 8)]


@torch.no_grad()
def gold(model, part, lang):
    ids = torch.tensor([tasks.ANSWERS.index(x) for x in corpus.SYMBOLS])
    tokens = part.tokenizer.batch([corpus.answer(x, lang) for x in corpus.SYMBOLS])
    return model.anchor.answers(ids), tokens.to(model.config.device)


def objective(model, part, lang, batch):
    if isinstance(part, TextDecoder):
        slots, tokens = batch
        return language_loss(part(slots, tokens[:, :-1]), tokens[:, 1:]).mean()
    tokens = part.tokenizer.batch([tasks.render(t, lang, 0) for t in batch])
    fields = pad_fields([tasks.structured_rows(t, 32) for t in batch], 32)
    with torch.no_grad():
        target = model.anchor.inputs(fields)
    slots, logits = part(tokens.to(model.config.device))
    mask = F.binary_cross_entropy_with_logits(logits, target.valid.float(), reduction='none')
    return (alignment(slots, target) + mask.mean(1)).mean()


def update(model, part, opt, lang, batch):
    part.train()
    opt.zero_grad(set_to_none=True)
    loss = objective(model, part, lang, batch)
    if not torch.isfinite(loss):
        raise ValueError('Nonfinite training loss')
    loss.backward()
    torch.nn.utils.clip_grad_norm_(part.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    return loss.detach()


@torch.no_grad()
def validate(model, part, lang, batches):
    part.eval()
    loss = torch.stack([objective(model, part, lang, b) for b in batches]).mean().item()
    if not math.isfinite(loss) or not all(torch.isfinite(p).all() for p in part.parameters()):
        raise ValueError('Nonfinite validation')
    record = dict(loss=loss)
    if isinstance(part, TextDecoder):
        decoded = part.decode(batches[0][0])
        parsed = [corpus.parse(d.text, lang) if not d.exhausted else (None, False) for d in decoded]
        record.update(semantic=sum(p[0] == s for p, s in zip(parsed, corpus.SYMBOLS, strict=True)),
                      fidelity=sum(p[1] for p in parsed), texts=[d.text for d in decoded],
                      exhausted=[d.exhausted for d in decoded])
    return record


def snapshot(part, opt, seed, step, curve):
    return dict(weights=part.state_dict(), optimizer=opt.state_dict(), seal=weight_hash(part),
                stream_seed=seed, step=step, curve=curve, cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state() if next(part.parameters()).is_cuda else None)


def reload_fit(model, key, state, seed, step):
    part, opt = make(model, key, seed)
    part.load_state_dict(state['weights'])
    opt.load_state_dict(state['optimizer'])
    if (weight_hash(part) != state['seal'] or state['step'] != step or state['stream_seed'] != seed
            or len(state['curve']) != step // INTERVAL or len(opt.state) != len(list(part.parameters()))
            or any(int(v['step']) != step for v in opt.state.values())):
        raise ValueError('Invalid recovery state')
    torch.set_rng_state(state['cpu'])
    if state['cuda'] is not None:
        torch.cuda.set_rng_state(state['cuda'])
    return part, opt


def pilot(model, folder, stream):
    # Synthetic fixture only. Discard all pilot parameters before fitting.
    batch = [dict(family='graph', start='e0', edges=[['e0', 'l0', 'e0']], labels=['l0'])] * 32
    folder.mkdir()
    key = 'encoder_en'
    part, opt = make(model, key, 134)
    update(model, part, opt, 'en', batch)
    path = folder/'pilot.pt'
    torch.save(snapshot(part, opt, 134, 1, []), path)
    parent.export(folder, 1, stream)
    update(model, part, opt, 'en', batch)
    expected = weight_hash(part)
    part, opt = reload_fit(model, key, torch.load(path, map_location='cpu', weights_only=True), 134, 1)
    update(model, part, opt, 'en', batch)
    if expected != weight_hash(part):
        raise ValueError('Replay failed')


def train(model, key, seed, splits, deadline):
    part, opt = make(model, key, seed)
    lang = key[-2:]
    encoder = isinstance(part, TextEncoder)
    if encoder:
        validation = [t for group in splits['validation'].values() for q in group for t in q]
        batches = [validation[i:i+64] for i in range(0, len(validation), 64)]
    else:
        batches = [gold(model, part, lang)]
    curve, losses = [], []
    cap = BUDGET[key]
    for i in range(1, cap + 1):
        if time.monotonic() >= deadline:
            raise TimeoutError('Incomplete; no scoring')
        batch = draw(splits[lang], seed, i) if encoder else batches[0]
        losses.append(update(model, part, opt, lang, batch))
        if i % INTERVAL == 0:
            point = validate(model, part, lang, batches)
            point.update(step=i, train=torch.stack(losses).mean().item())
            losses.clear()
            curve.append(point)
            print(seed, key, i, point['loss'], point.get('semantic'), flush=True)
    return snapshot(part, opt, seed, cap, curve)


def seals(models, parts):
    return {str(seed): dict(reference=frozen(model), parts={k: weight_hash(p) for k, p in parts[seed].items()})
            for seed, model in models.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--deadline', required=True, type=int)
    parser.add_argument('--stream', action='store_true')
    parser.add_argument('--resume', type=Path, help='Verified seed boundaries, before test start only')
    parser.add_argument('--seconds', required=True, type=int, help='Remaining worker allowance')
    args = parser.parse_args()
    end = time.monotonic() + args.seconds
    if not 0 < args.seconds <= 14400 or 'T4' not in torch.cuda.get_device_name():
        raise ValueError('Expected one T4 within original deadline')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = args.output
    out.mkdir(exist_ok=False)
    vocab = parent.vocabulary()
    models = {s: restore(args.parent, vocab, s, 'cuda') for s in parent.SEEDS}
    splits = corpus.generate()
    plan = dict(revision=args.revision, parent=PARENT, deadline=args.deadline,
                hardware=torch.cuda.get_device_name(), vram=torch.cuda.get_device_properties(0).total_memory,
                torch=str(torch.__version__), cuda=torch.version.cuda, python=platform.python_version(),
                splits={k: data.identity(v) for k, v in splits.items()},
                tokenizers={k: corpus.tokenizer(k).identity for k in ('en','es')},
                initial={str(s): frozen(m) for s, m in models.items()})
    expected = json.loads(Path('docs/experiments/d13-inputs.json').read_bytes())
    if any(plan[k] != v for k, v in expected.items()):
        raise ValueError('Input freeze mismatch')
    print('Verified parents and splits', plan, flush=True)
    if not args.resume:
        pilot(models[13100], out/'pilot', args.stream)
    elif (args.resume/'scoring').exists() or not (args.resume/'13100.pt').exists():
        raise ValueError('Require completed first seed and unscored boundary')
    parts, curves = {}, {}
    for index, (s, model) in enumerate(models.items()):
        filename = f'{s}.pt'
        seeds = {k: s*10+i for i,k in enumerate(PARTS)}
        existing = args.resume and (args.resume/filename).exists()
        if existing:
            path = args.resume/filename
        else:
            folder = out/str(s)
            folder.mkdir()
            path = folder/filename
            states = {k: train(model, k, seed, splits, end) for k, seed in seeds.items()}
            torch.save(dict(plan=plan, states=states), path)
        saved = torch.load(path, map_location='cpu', weights_only=True)
        if saved['plan'] != plan:
            raise ValueError('Changed run identity')
        states = saved['states']
        parts[s] = {k: reload_fit(model, k, states[k], seed, BUDGET[k])[0]
                    .eval().requires_grad_(False) for k, seed in seeds.items()}
        curves[str(s)] = {k: v['curve'] for k, v in states.items()}
        if frozen(model) != plan['initial'][str(s)]:
            raise ValueError('Frozen drift')
        if not existing:
            parent.export(folder, index+2, args.stream)
    before = seals(models, parts)
    scoring = out/'scoring'
    scoring.mkdir()
    for name, value in [('plan',plan), ('curves',curves), ('seals',before)]:
        write_json(scoring/f'{name}.json', value)
    parent.export(scoring, 5, args.stream)
    rows, diagnostics = [], {}
    for s, m in models.items():
        rows.extend(d13_eval.evaluate(s, m, {}, splits['test'], reference=True)[0])
    stats = d13_stats.reference_summary(rows)
    reference_pass = stats['reference_pass']
    if reference_pass:
        for s, m in models.items():
            more, diagnostics[str(s)] = d13_eval.evaluate(s, m, parts[s], splits['test'], reference=False)
            rows.extend(more)
            print('Evaluated', s, flush=True)
    after = seals(models, parts)
    if before != after:
        raise ValueError('Seal mismatch')
    if reference_pass:
        stats = d13_stats.summarize(rows)
    calibration = all(c[k][-1]['semantic']==16 for c in curves.values() for k in PARTS[2:])
    stats.update(calibration_pass=calibration, advance=reference_pass and calibration and stats.get('integration_pass',False))
    result = out/'result'
    result.mkdir()
    for name, value in [('predictions', rows), ('diagnostics', diagnostics), ('summary', stats), ('after',after)]:
        if name in ('predictions', 'diagnostics'):
            raw = json.dumps(value, allow_nan=False, separators=(',', ':')).encode()
            (result/f'{name}.json.gz').write_bytes(gzip.compress(raw, mtime=0))
        else:
            write_json(result/f'{name}.json', value)
    write_json(result/'complete.json', dict(files={p.name:parent.digest(p) for d in (result,scoring) for p in d.iterdir()},
                                           status='scored' if reference_pass else 'weak reference',updates=sum(BUDGET.values())*len(models)))
    parent.export(result, 6, args.stream)


if __name__ == '__main__':
    main()
