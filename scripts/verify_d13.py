"""Offline 13D publication check: PYTHONPATH=src:. python -m scripts.verify_d13."""
import gzip
import json
import math
from pathlib import Path
import re

from scripts import d13_data as corpus, d13_stats as stats, role_core, run_d13 as run
from trashpanda.cognition import data, tasks
from trashpanda.cognition.training import pad_fields

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'reports/cognition/d13'
FILES = ('plan.json', 'curves.json', 'seals.json', 'after.json', 'summary.json',
         'predictions.json.gz', 'diagnostics.json.gz')
SEEDS = tuple(run.parent.SEEDS)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _object(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), 'Duplicate JSON key')
    return result


def _read(path):
    with (gzip.open if path.suffix == '.gz' else open)(path, 'rb') as stream:
        return json.load(stream, object_pairs_hook=_object)


def _loss(value):
    return type(value) in (float, int) and 0 <= value and math.isfinite(value)


def _plan(folder, splits):
    archive = ROOT / run.ARCHIVE
    require(run.parent.digest(archive / 'complete.json') == run.PARENT, 'Wrong parent receipt')
    for name, digest in _read(archive / 'complete.json')['files'].items():
        require(run.parent.digest(archive / name) == digest, f'Damaged parent {name}')
    weights = _read(archive / 'seals.json')
    plan = _read(folder / 'plan.json')
    freeze = _read(ROOT / 'docs/experiments/d13-inputs.json')
    for key, expected in freeze.items():
        require(plan[key] == expected, f'Frozen {key} changed')
    require(plan['parent'] == run.PARENT and 'T4' in plan['hardware']
            and re.fullmatch('[0-9a-f]{40}', plan['revision'])
            and all(type(plan[k]) is int and plan[k] > 0 for k in ('deadline', 'vram'))
            and all(isinstance(plan[k], str) and plan[k] for k in ('torch', 'cuda', 'python')),
            'Invalid run identity')
    require(plan['splits'] == {k: data.identity(v) for k, v in splits.items()}, 'Split mismatch')
    require(plan['tokenizers'] == {k: corpus.tokenizer(k).identity for k in stats.LANGUAGES},
            'Tokenizer mismatch')
    seals = _read(folder / 'seals.json')
    require(seals == _read(folder / 'after.json') and seals.keys() == set(map(str, SEEDS)),
            'Changed or missing seals')
    for seed, sealed in seals.items():
        require(sealed['reference'] == plan['initial'][seed]
                and sealed['reference']['weights'] == weights[f'{seed}-separate'],
                f'Reference drift: {seed}')
        parts = sealed['parts']
        require(parts.keys() == set(run.PARTS) and all(re.fullmatch('[0-9a-f]{64}', v)
                                                     for v in parts.values()), f'Invalid seals: {seed}')


def _scores(record, target, gold):
    texts, exhausted = record['texts'], record['exhausted']
    require(type(texts) is list and all(type(t) is str for t in texts)
            and type(exhausted) is list and all(type(e) is bool for e in exhausted),
            'Invalid decoder outputs')
    correct, fidelity = [], []
    for text, done, symbol in zip(texts, exhausted, gold, strict=True):
        if target == 'original':
            answer = text
        else:
            answer, canonical = corpus.parse(text, target)
            fidelity.append(not done and canonical)
        correct.append(not done and answer == symbol)
    return correct, fidelity if target != 'original' else None


def _calibration(curves):
    require(curves.keys() == set(map(str, SEEDS)), 'Wrong curve seeds')
    passed = True
    for seed, parts in curves.items():
        require(parts.keys() == set(run.PARTS), f'Wrong curves: {seed}')
        for key, curve in parts.items():
            steps = range(run.INTERVAL, run.BUDGET[key] + 1, run.INTERVAL)
            for step, point in zip(steps, curve, strict=True):
                label = f'{seed}/{key}/{step}'
                require(type(point['step']) is int and point['step'] == step
                        and _loss(point['train']) and _loss(point['loss']), f'Invalid curve: {label}')
                if key.startswith('decoder'):
                    correct, fidelity = _scores(point, key[-2:], corpus.SYMBOLS)
                    require(type(point['semantic']) is int and point['semantic'] == sum(correct)
                            and type(point['fidelity']) is int and point['fidelity'] == sum(fidelity),
                            f'Calibration mismatch: {label}')
                    if step == run.BUDGET[key]:
                        passed &= all(correct)
    return passed


def _predictions(rows, test):
    gold = {(group, i): [tasks.execute(t)[0] for t in quartet]
            for group, worlds in test.items() for i, quartet in enumerate(worlds)}
    reference = []
    for row in rows:
        world = row['group'], row['world']
        require(row['seed'] in SEEDS and world in gold, f'Unknown prediction: {world}')
        correct, fidelity = _scores(row, row['target'], gold[world])
        require(row['correct'] == correct and row['fidelity'] == fidelity,
                f'Prediction mismatch: {row["seed"]}/{world}/{row["source"]}/{row["target"]}')
        if (row['template'], row['source'], row['target']) == stats.REFERENCE:
            reference.append(row)
    # The stats index rejects duplicates and checks quartet types and cell identities.
    require(len(reference) == len(SEEDS) * len(gold), 'Incomplete reference')
    summary = stats.reference_summary(reference)
    if summary['reference_pass']:
        return stats.summarize(rows)
    require(len(rows) == len(reference), 'Scored beyond weak reference')
    return summary


def _diagnostics(records, test, passed):
    if not passed:
        require(records == {}, 'Unexpected diagnostics for weak reference')
        return
    require(records.keys() == set(map(str, SEEDS)), 'Wrong diagnostics seeds')
    targets = {}
    for group, worlds in test.items():
        fields = pad_fields([tasks.structured_rows(t, 32) for q in worlds for t in q], 32)
        masks = role_core.layout(fields, 'separate')[:, :, 0].ne(0).tolist()
        for i, mask in enumerate(masks):
            targets[group, i // 4, i % 4] = mask
    for seed, rows in records.items():
        pending = {(key, template, lang) for key in targets for template in (0, 1)
                   for lang in stats.LANGUAGES}
        for row in rows:
            key = row['group'], row['world'], row['member']
            identity = key, row['template'], row['lang']
            require(all(type(row[k]) is int for k in ('seed', 'world', 'member', 'template'))
                    and row['seed'] == int(seed) and identity in pending,
                    f'Unexpected diagnostic: {seed}/{identity}')
            pending.remove(identity)
            scores = row['alignment']
            require(scores.keys() == {'fact', 'query'} and all(map(_loss, scores.values())),
                    f'Invalid alignment: {seed}/{identity}')
            truth, raw, used = row['target_valid'], row['raw_valid'], row['valid']
            for mask in (truth, raw, used):
                require(type(mask) is list and len(mask) == 32 and all(type(b) is bool for b in mask),
                        f'Invalid mask: {seed}/{identity}')
            forced = not any(raw)
            # Argmax position cannot be recovered without logits, but must be a singleton.
            require(truth == targets[key] and row['forced_valid'] is forced
                    and (sum(used) == 1 if forced else used == raw)
                    and row['exact_mask'] is (truth == used), f'Mask mismatch: {seed}/{identity}')
            for name, left, right in [('missing', truth, used), ('spurious', used, truth)]:
                indices = [i for i in range(32) if left[i] and not right[i]]
                require(row[name] == indices and all(type(i) is int for i in row[name]),
                        f'Invalid {name}: {seed}/{identity}')
        require(not pending, f'Missing diagnostics: {seed}')


def verify(splits, folder=REPORT):
    """Check flattened scoring/result files against regenerated splits; return verified summary."""
    folder = Path(folder)
    receipt = _read(folder / 'complete.json')
    require(receipt['files'] == {name: run.parent.digest(folder / name) for name in FILES},
            'Receipt hash or file inventory mismatch')
    require(type(receipt['updates']) is int and receipt['updates'] == len(SEEDS) * sum(run.BUDGET.values()),
            'Wrong update budget')
    _plan(folder, splits)
    calibration = _calibration(_read(folder / 'curves.json'))
    summary = _predictions(_read(folder / 'predictions.json.gz'), splits['test'])
    passed = summary['reference_pass']
    require(receipt['status'] == ('scored' if passed else 'weak reference'), 'Wrong receipt status')
    summary.update(calibration_pass=calibration,
                   advance=passed and calibration and summary.get('integration_pass', False))
    # Compare JSON types too: a numeric 1 must not stand in for a gate boolean.
    require(json.dumps(summary, sort_keys=True) == json.dumps(_read(folder / 'summary.json'), sort_keys=True),
            'Summary mismatch')
    _diagnostics(_read(folder / 'diagnostics.json.gz'), splits['test'], passed)
    return summary


if __name__ == '__main__':
    result = verify(corpus.generate())
    print('Verified 13D:', {k: result[k] for k in ('reference_pass', 'calibration_pass', 'advance')})
