"""Prepare verified 14A training pairs and validation quartets, never test rows."""
import argparse
from copy import deepcopy
from itertools import product
import gzip
from hashlib import sha256
import json
from pathlib import Path
import random

from scripts import e14_data as data
from trashpanda.provenance.core import canonical_bytes

SUPPORT = Path(__file__).resolve().parents[1] / 'reports/cognition/e14a/support-v2.1.json'
SPLITS = ('en', 'es', 'validation')


def prepare(path):
    reference = json.loads(SUPPORT.read_text())
    scored, trained, previous = data.history()
    for name, ids in [('scored', scored), ('trained', trained), ('d13', previous)]:
        if sha256(canonical_bytes(sorted(ids))).hexdigest() != reference['history'][name]['sha256']:
            raise ValueError(f'Historical digest mismatch: {name}')
    pools = {split: {group: [] for group in data.TRAIN} for split in SPLITS}

    def collect(split, group, cases):
        pools[split][group].append(cases)

    report = data.reserve(scored | previous, trained, observer=collect)
    if not report['feasible'] or report['pools'] != reference['pools']:
        raise ValueError('Reservation differs from support-v2.1')
    with open(path, 'wb') as raw, gzip.GzipFile(filename='', mode='wb', fileobj=raw,
                                                compresslevel=6, mtime=0) as out:
        out.write(json.dumps(pools, separators=(',', ':'), sort_keys=True).encode())


def load(path):
    with gzip.open(path, 'rt', encoding='utf-8') as source:
        pools = json.load(source)
    if set(pools) != set(SPLITS):
        raise ValueError('Unexpected splits')
    reference = json.loads(SUPPORT.read_text())['pools']
    for split, groups in pools.items():
        if set(groups) != set(data.TRAIN):
            raise ValueError(f'Unexpected groups in {split}')
        for group, rows in groups.items():
            digest = sha256()
            for cases in rows:
                digest.update(canonical_bytes(cases) + b'\n')
            if digest.hexdigest() != reference[split][group]['sha256']:
                raise ValueError(f'Pool digest mismatch: {split}/{group}')
    return pools


class Stream:
    """Arm-independent batches. Each deck contains indices of whole A/B worlds."""

    def __init__(self, pools, seed, size):
        if size not in (16, 64):
            raise ValueError('Expected batch size 16 or 64')
        self.pools = pools
        self.seed = seed
        self.size = size
        self.step = 0
        self._count = size // (2 * len(data.TRAIN))
        self._lengths = {(s, g): len(pools[s][g]) for s in ('en', 'es') for g in data.TRAIN}
        if min(self._lengths.values()) < self._count:
            raise ValueError('Pool too small for distinct worlds')
        self._remaining = {key: [] for key in self._lengths}
        self._epochs = dict.fromkeys(self._lengths, 0)

    def _draw(self, key):
        deck = self._remaining[key]
        chosen = [deck.pop() for _ in range(min(self._count, len(deck)))]
        if len(chosen) == self._count:
            return chosen

        rng = random.Random(f'{self.seed}:{key[0]}:{key[1]}:{self._epochs[key]}')
        self._epochs[key] += 1
        deck.extend(range(self._lengths[key]))
        rng.shuffle(deck)
        # At a boundary, defer conflicts without losing them from the new epoch.
        deferred = []
        while len(chosen) < self._count:
            index = deck.pop()
            (deferred if index in chosen else chosen).append(index)
        if deferred:
            deck.extend(deferred)
            rng.shuffle(deck)
        return chosen

    def next(self):
        block, offset = divmod(self.step, 4)
        routes = list(product(('en', 'es'), repeat=2))
        random.Random(f'{self.seed}:routes:{block}').shuffle(routes)
        src, dst = routes[offset]
        rows = [task for group in data.TRAIN for i in self._draw((src, group))
                for task in self.pools[src][group][i]]
        self.step += 1
        return rows, src, dst

    def state_dict(self):
        return dict(seed=self.seed, size=self.size, step=self.step, lengths=self._lengths.copy(),
                    epochs=self._epochs.copy(), remaining=deepcopy(self._remaining))

    def load_state_dict(self, state):
        if (state['seed'], state['size'], state['lengths']) != (self.seed, self.size, self._lengths):
            raise ValueError('Incompatible stream configuration')
        self.step = state['step']
        self._epochs = state['epochs'].copy()
        self._remaining = deepcopy(state['remaining'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    prepare(parser.parse_args().path)
