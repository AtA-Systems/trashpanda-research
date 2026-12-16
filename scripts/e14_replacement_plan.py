"""Offline 14D refit budgets, separate from the P/C training ledger."""
import json

from scripts import e14_confirmation as confirmation

_ROLES = (('encoder', 'en'), ('encoder', 'es'), ('decoder', 'en'), ('decoder', 'es'))


def _parents(trials):
    if not isinstance(trials, list) or not trials or not all(isinstance(t, dict) for t in trials):
        raise ValueError('Expected a nonempty P/C job list')
    try:
        size = trials[0]['size']
        blocks = len({t['seed'] for t in trials})
        configs = {t['arm']: t['config'] for t in trials if t['arm'] != 'prefix'}
        expected = confirmation.trials(size, blocks, configs)
        # Compare complete records independent of order, distinguishing bool/int/float.
        actual = sorted(trials, key=lambda t: t['key'])
        canonical = sorted(expected, key=lambda t: t['key'])
        if json.dumps(actual, sort_keys=True) != json.dumps(canonical, sort_keys=True):
            raise ValueError('Jobs differ from the complete confirmation plan')
    except (KeyError, TypeError) as exc:
        raise ValueError('Malformed confirmation job') from exc
    return [t for t in expected if t['endpoint'] == 'C' and t['arm'] == 'S']


def replacements(trials):
    """Return four independent refit rows per C/S parent, ordered by seed.

    Replay the parent's global stage interval and local LR schedule, routing
    only the named component. Each four-batch block uses each source twice
    and each destination twice. Rows count presentations, not unique worlds.
    Seeds depend on parent identity, never on job order or other blocks.
    """
    ledger = []
    for parent in _parents(trials):
        start, end = parent['start'], parent['end']
        updates = (end - start) // 2
        for index, (role, language) in enumerate(_ROLES):
            seed = 15000 + 4 * (parent['seed'] - 14000) + index
            ledger.append(dict(key=f'14D-{seed}', seed=seed, parent_key=parent['key'],
                               parent_seed=parent['seed'], role=role, language=language,
                               config=parent['config'], size=parent['size'], start=start, end=end,
                               updates=updates, rows=updates * parent['size']))
    return ledger
