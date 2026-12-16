"""14B/C terminal panel replay and scoring. The caller owns access and run locks.

Masks are lowercase 64-digit hex, bit i for world i. Exposure masks mark
pre-13D training overlap; intersect relevant/irrelevant and their complements
within the 256-world universe to recover the four joint edit strata.
"""
import gzip
from hashlib import sha256
import json

import torch

from scripts import e14_data as data, e14_metrics, e14_validation
from scripts.e14_metrics import GROUPS, ROUTES
from scripts.e14_stream import SUPPORT
from trashpanda.cognition import tasks
from trashpanda.provenance.core import canonical_bytes

WORLDS = 256
ROLES = ('base', 'relevant', 'irrelevant')


def prepare(path):
    """Replay all reservations but materialize only terminal quartets."""
    reference = json.loads(SUPPORT.read_text())
    scored, trained, previous = data.history()
    for name, ids in [('scored', scored), ('trained', trained), ('d13', previous)]:
        digest = sha256(canonical_bytes(sorted(ids))).hexdigest()
        if reference['history'][name] != dict(count=len(ids), sha256=digest):
            raise ValueError(f'Historical digest mismatch: {name}')
    worlds = {group: [] for group in GROUPS}
    masks = {group: dict.fromkeys(ROLES, 0) for group in GROUPS}

    def collect(group, cases, flags):
        bit = 1 << len(worlds[group])
        worlds[group].append(cases)
        for role, exposed in zip(ROLES, flags, strict=True):
            if exposed:
                masks[group][role] |= bit

    report = data.reserve(scored | previous, trained, test_collector=collect)
    if (not report['feasible'] or report['pools'] != reference['pools']
            or data.SEEDS != reference['seeds'] or report['distinct_facts'] != reference['distinct_facts']):
        raise ValueError('Reservation differs from support-v2.1')
    exposures = {g: {key: f'{mask:064x}' for key, mask in roles.items()}
                 for g, roles in masks.items()}
    panel = dict(worlds=worlds, exposures=exposures)
    _verify(panel, reference['pools']['test'])
    with open(path, 'wb') as raw, gzip.GzipFile(filename='', mode='wb', fileobj=raw,
                                                compresslevel=6, mtime=0) as out:
        out.write(canonical_bytes(panel))


def _verify(panel, reference):
    if set(panel) != {'worlds', 'exposures'} or any(set(v) != set(GROUPS) for v in panel.values()):
        raise ValueError('Unexpected terminal panel layout')
    for group, worlds in panel['worlds'].items():
        expected = reference[group]
        digest = sha256()
        for cases in worlds:
            digest.update(canonical_bytes(cases) + b'\n')
        if (len(worlds) != WORLDS or any(len(q) != 4 for q in worlds)
                or digest.hexdigest() != expected['sha256']):
            raise ValueError(f'Test digest mismatch: {group}')
        masks = panel['exposures'][group]
        if set(masks) != set(ROLES) or any(
                not isinstance(v, str) or len(v) != 64 or set(v) - set('0123456789abcdef')
                for v in masks.values()):
            raise ValueError(f'Invalid exposure masks: {group}')
        values = {key: int(v, 16) for key, v in masks.items()}
        if {key: v.bit_count() for key, v in values.items()} != expected['exposed']:
            raise ValueError(f'Exposure mismatch: {group}')
        if group == 'variables':
            r, i = values['relevant'], values['irrelevant']
            joint = dict(neither=WORLDS - (r | i).bit_count(), both=(r & i).bit_count(),
                         relevant_only=(r & ~i).bit_count(), irrelevant_only=(i & ~r).bit_count())
            if joint != expected['edit_exposure']:
                raise ValueError('Lookup edit strata mismatch')


def load(path):
    with gzip.open(path, 'rt', encoding='utf-8') as source:
        panel = json.load(source)
    _verify(panel, json.loads(SUPPORT.read_text())['pools']['test'])
    return panel


@torch.no_grad()
def score(model, panel):
    """Score a loaded panel once, without validation loss or training state changes."""
    if model.arm not in ('S', 'J', 'J0', 'M', 'M+'):
        raise ValueError('Expected a terminal text model')
    worlds = panel['worlds']
    if set(worlds) != set(GROUPS) or any(
            len(group) != WORLDS or any(len(q) != 4 for q in group) for group in worlds.values()):
        raise ValueError('Expected 256 terminal quartets per task')
    rows = [row for group in GROUPS for quartet in worlds[group] for row in quartet]
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        outputs = e14_validation.generate(model, rows, 512, optimized=True)
    finally:
        for module, training in modes:
            module.training = training
    if set(outputs) != set(ROUTES) or any(len(v) != len(rows) for v in outputs.values()):
        raise ValueError('Incomplete terminal generation')
    # Solve only after generation; neither gold answers nor exposures enter decoding.
    answers = [tasks.execute(row)[0] for row in rows]
    cells = {}
    for index, group in enumerate(GROUPS):
        section = slice(index * WORLDS * 4, (index + 1) * WORLDS * 4)
        cells[group] = {f'{src}-{dst}': e14_metrics._cell(
            outputs[src, dst][section], answers[section], dst, terminal=True)
            for src, dst in ROUTES}
    return dict(cells=cells, exposures={g: panel['exposures'][g].copy() for g in GROUPS})
