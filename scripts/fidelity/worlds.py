"""COG-EXP-012: new worlds under the exact M1 grammar, without fitting."""
from collections import Counter
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from trashpanda.cognition import data, tasks
from trashpanda.cognition.config import resolve
from trashpanda.cognition.language import Tokenizer
from trashpanda.provenance.core import canonical_bytes

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / 'reports/cognition'
DEPTHS = range(2, 8)
# Number per answer for graph; half as many for each variable operation.
QUOTAS = {'validation': 4, 'test': 32}
SEED = 12001


def world_id(task):
    # A different question on the same underlying world isn't a fresh world.
    content = (sorted(task['edges']) if task['family'] == 'graph'
               else task['instructions'])
    return data.identity([task['family'], content])


def reference():
    """Recreate every M1 split to exclude worlds, never consult predictions."""
    runs = json.loads((REPORTS / 'colab-plan.json').read_bytes())['runs']
    if [r['seed'] for r in runs] != [0, 1, 2]:
        raise ValueError('Expected all three M1 seeds')
    seen, vocabularies = set(), []
    with TemporaryDirectory() as tmp:
        for run in runs:
            folder = Path(tmp) / str(run['seed'])
            cfg = resolve('latent-core-research', run['config'])
            manifest = data.prepare(folder, cfg)
            if (data.identity(manifest) != run['data_identity'] or
                    manifest['payloads'] != run['split_payloads']):
                raise ValueError('M1 dataset identity mismatch')
            _, vocab, splits = data.load(folder)
            vocabularies.append(vocab)
            seen.update(world_id(row['structured']) for rows in splits.values()
                        for row in rows if row['task_family'] != 'memory')
    common = {lang: set.intersection(*(set(v[lang]) for v in vocabularies))
              for lang in ('en', 'es')}
    return seen, common


def operation(task):
    if task['family'] == 'graph':
        return 'follow'
    return next(op for op, lhs, _ in reversed(task['instructions']) if lhs == task['target'])


def variants(task, depth, split, vocab):
    answer, _ = tasks.execute(task)
    fields = [list(row) for row in tasks.structured_rows(task, 32)]
    for template in (0, 1):
        text = {lang: tasks.render(task, lang, template) for lang in ('en', 'es')}
        for lang, sentence in text.items():
            tokens = sentence.split()
            if len(tokens) + 2 > Tokenizer.MAX_LENGTH or set(tokens + [answer]) - vocab[lang]:
                raise ValueError('Tokenizer coverage failure')
            if tasks.parse(sentence, lang) != task:
                raise ValueError('Non-equivalent rendering')
        yield dict(world=world_id(task), split=split, task=task['family'], depth=depth,
                   operation=operation(task), template=template, answer=answer,
                   fields=fields, text=text)


def generate():
    seen, vocab = reference()
    rng = random.Random(SEED)
    result = {}
    for split, quota in QUOTAS.items():
        rows = result[split] = []
        for depth in DEPTHS:
            for family in ('graph', 'variables'):
                targets = ({('follow', x): quota for x in tasks.ENTITIES} if family == 'graph'
                           else {(op, x): quota // 2 for op in ('set', 'copy') for x in tasks.VALUES})
                remaining = Counter(targets)
                for _ in range(100_000):
                    episodes, _ = data._world(rng, family, depth, 0)
                    task = episodes[0][0]
                    key = operation(task), tasks.execute(task)[0]
                    if not remaining[key] or world_id(task) in seen:
                        continue
                    seen.add(world_id(task))
                    rows.extend(variants(task, depth, split, vocab))
                    remaining[key] -= 1
                    if not remaining.total():
                        break
                else:
                    raise ValueError(f'Cannot fill {split} {family} depth {depth}: {remaining}')
        # Seeded order within cells; a cyclic shuffle never crosses a cell.
        rng.shuffle(rows)
        rows.sort(key=cell)
    return result


def cell(row):
    return row['task'], row['operation'], row['depth'], row['template']


def payload(rows):
    return b''.join(canonical_bytes(row) + b'\n' for row in rows)
