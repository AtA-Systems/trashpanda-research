"""Offline accounting of sealed 14D refit histories, without checkpoint access."""
from itertools import product
import math
import random
import re

from scripts import e14_lock as lock, e14_plan as plan


def _updates(t, sampler_seed, step):
    # Each complete four-route block selects each role twice. Only the final
    # partial block needs the parent's shuffle, on the absolute replay clock.
    block, tail = divmod(step, 4)
    routes = list(product(('en', 'es'), repeat=2))
    random.Random(f'{sampler_seed}:routes:{block}').shuffle(routes)
    index = 0 if t['role'] == 'encoder' else 1
    return 2 * (block - t['start'] // 4) + sum(
        route[index] == t['language'] for route in routes[:tail])


def _finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def verify(seal, histories):
    """Return logical role budgets; component hashes are not checkpoint hashes."""
    lock.check_seal(seal)
    trials = lock.refits()
    keys = {t['key'] for t in trials}
    if (not seal['include_d'] or len(keys) != 20 or not isinstance(histories, dict)
            or set(histories) != keys):
        raise ValueError('Expected the complete sealed 14D history set')
    parents = {t['key']: t for t in lock.jobs()}
    anchors, tokenizers, roles = {}, {}, {}
    for t in trials:
        key, parent, lang = t['key'], t['parent_key'], t['language']
        rows = histories[key]
        points, saves = plan.checks(dict(t, arm='14D'))
        if not isinstance(rows, list) or len(rows) != len(points):
            raise ValueError(f'Incomplete history: {key}')
        previous = 0
        for step, row in zip(points, rows):
            updates = _updates(t, parents[parent]['sampler_seed'], step)
            if (not isinstance(row, dict) or type(row.get('step')) is not int or row['step'] != step
                    or type(row.get('updates')) is not int or row['updates'] != updates):
                raise ValueError(f'Wrong step or route count: {key} at {step}')
            if (not _finite(row.get('loss')) or 'train_loss' not in row
                    or not (_finite(row['train_loss']) if updates > previous else row['train_loss'] is None)
                    or any(not _finite(row.get(k)) or row[k] <= 0
                           for k in ('train_seconds', 'validation_seconds'))):
                raise ValueError(f'Invalid loss or timing: {key} at {step}')
            if (any(not isinstance(row.get(k), str) or not re.fullmatch('[0-9a-f]{64}', row[k])
                    for k in ('parent_sha', 'anchor_sha', 'tokenizer_sha', 'component_sha'))
                    or row['parent_sha'] != seal['hashes'][parent]
                    or anchors.setdefault(parent, row['anchor_sha']) != row['anchor_sha']
                    or tokenizers.setdefault(lang, row['tokenizer_sha']) != row['tokenizer_sha']):
                raise ValueError(f'Invalid refit provenance: {key} at {step}')
            previous = updates
        if previous != t['updates'] or previous * t['size'] != t['rows']:
            raise ValueError(f'Wrong terminal budget: {key}')
        roles[key] = dict(**t, validations=len(points), planned_saves=len(saves),
                          train_seconds=sum(r['train_seconds'] for r in rows),
                          validation_seconds=sum(r['validation_seconds'] for r in rows),
                          terminal_loss=rows[-1]['loss'], parent_sha=seal['hashes'][parent],
                          anchor_sha=anchors[parent], tokenizer_sha=tokenizers[lang],
                          component_sha=rows[-1]['component_sha'], checkpoint_sha=seal['hashes'][key],
                          history_sha256=lock.digest(rows))
    totals = {k: sum(role[k] for role in roles.values()) for k in
              ('updates', 'rows', 'validations', 'planned_saves', 'train_seconds', 'validation_seconds')}
    if not all(map(_finite, totals.values())):
        raise ValueError('Nonfinite budget')
    return dict(seal_sha256=lock.digest(seal), roles=roles, totals=totals)
