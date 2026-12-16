"""Experiment 14B–D frozen plan and one-shot scoring barriers. No example access."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re

from scripts import e14_confirmation as pc
from scripts.e14_replacement_plan import replacements

SUPPORT = '18bdbf416332b8c40ae35cc5b770c2212d0e4ffb04318559603f4631070ff5f0'
CALIBRATION = '94fef4852af9771dc004999cfbe58311df3be1ef61367ff1ac2800dfbf98e5d1'
POOLS = 'a71217f6993d315bfc77e15df85ba08eeec93f04a49bf1ae234d0505bc257b8b'
SOFTWARE = 'f90a4261c8c8f9723967ab5fec7432af5340a151'
ENV = ['2.14.1+cu130', '13.0', '5.24.1', '3.13.18']
START = 1797382359
DEADLINE = START + 36 * 3600
BLOCKS = 5


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def jobs():
    raw = (pc.ROOT/'calibration.json').read_bytes()
    if (sha256(raw).hexdigest() != CALIBRATION or
            sha256((pc.ROOT/'support-v2.1.json').read_bytes()).hexdigest() != SUPPORT):
        raise ValueError('Changed calibration or split manifest')
    fitted = json.loads(raw)
    configs = {arm: entry['index'] for arm, entry in fitted['variation']['measured']['selection'].items()}
    group = pc.trials(64, BLOCKS, configs)
    if group != fitted['candidate_only']['main']:
        raise ValueError('Resource schedule drift')
    return group


def refits():
    return replacements(jobs())


def check_base(base):
    if (base.get('phase') != 'PC' or base.get('start') != START or base.get('deadline') != DEADLINE
            or base.get('env') != ENV or base.get('software') != SOFTWARE or base.get('pools') != POOLS
            or not re.fullmatch('[0-9a-f]{40}', base.get('revision', ''))
            or not re.fullmatch('[0-9a-f]{64}', base.get('archive', ''))):
        raise ValueError('Unrecognized confirmation identity')


def seal(base, receipts, include_d):
    """Require every terminal, including prefixes. Never score a best or partial substitute."""
    check_base(base)
    trials = jobs() + (refits() if include_d else [])
    if type(include_d) is not bool or set(receipts) != {t['key'] for t in trials}:
        raise ValueError('Incomplete terminal set')
    hashes = {}
    for t in trials:
        key = t['key']
        rec = receipts[key]
        identity = dict(base=base, trial=t, step=t['end'])
        if digest(rec['identity']) != digest(identity) or not re.fullmatch('[0-9a-f]{64}', rec['sha']):
            raise ValueError('Invalid terminal identity')
        hashes[key] = rec['sha']
    if len(set(hashes.values())) != len(trials):
        raise ValueError('Duplicate terminal checkpoint')
    return dict(base=base, support=SUPPORT, calibration=CALIBRATION, hashes=hashes, include_d=include_d)


def check_seal(record):
    trials = jobs() + (refits() if record['include_d'] else [])
    receipts = {t['key']: dict(sha=record['hashes'].get(t['key'], ''),
                identity=dict(base=record['base'], trial=t, step=t['end'])) for t in trials}
    if seal(record['base'], receipts, record['include_d']) != record:
        raise ValueError('Seal drift')


def claim(folder, record, key, scope):
    """Controller-only durable claim BEFORE inference. A crash never permits automatic replay."""
    check_seal(record)
    if scope == 'main':
        allowed = {t['key'] for t in jobs() if t['arm'] != 'prefix'}
    elif scope == 'replacement' and record['include_d']:
        allowed = {r['parent_key'] for r in refits()}
    else:
        raise ValueError('Invalid score scope')
    if key not in allowed:
        raise ValueError('Ineligible scoring target')
    root = Path(folder)
    root.mkdir(exist_ok=True, parents=True)
    with (root / f'{scope}-{key}.lock').open('x') as f:
        f.write(digest(record))
        f.flush()
        os.fsync(f.fileno())
    fd = os.open(root, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
