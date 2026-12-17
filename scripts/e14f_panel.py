"""14F score-time panel transport. Never use a preparation routine from 14A-D."""
from hashlib import sha256
import json
from pathlib import Path
import platform
import random
import sys

from scripts import e14f_audit as audit, e14f_design as design
from scripts.e14f_identity import require, same
from trashpanda.provenance.core import canonical_bytes

REPORT = Path(__file__).resolve().parents[1]/'reports/cognition/e14f/reservation.json'
REPORT_SHA = '9db9b3e2771b994e88bba5fea5508e258f524bfd49d52ef3afbe6ee335d7baa0'
PANEL = 'ac9a9d2e97192ef7002e46cf1cbc2139978dd9272accff88885119f2991e280e'
LEDGER = '661273bf360ace965e0a7748bdfd6475298a1b0f2b9a23cae5c6b682e28def43'


def proof():
    raw = REPORT.read_bytes()
    require(sha256(raw).hexdigest() == REPORT_SHA, 'Wrong reservation proof')
    report = json.loads(raw)
    require(report['feasible'] is True and report['design_sha256'] == audit.PLAN and
            report['commitment'] == PANEL == audit.digest(report['reservation']), 'Invalid proof')
    return report


def check(groups):
    # Commitment includes exact task-local order, arity, spelling and fact order.
    expected = proof()['reservation']['tasks']
    require(set(groups) == set(expected), 'Wrong task inventory')
    for task, row in expected.items():
        cases = groups[task]
        require(len(cases) == row['accepted'] == 256 and
                all(len(q) == design.QUESTIONS[task] for q in cases), 'Wrong panel dimensions')
        h = sha256()
        for world in cases:
            h.update(canonical_bytes(world) + b'\n')
        require(h.hexdigest() == row['sha256'], 'World order or content changed')
    return groups


def materialize(fitted, inventory):
    """Custodian only, after a verified fit seal. Return bytes, never a ledger or file name."""
    from scripts.e14f_runner import approved
    from scripts.e14f_evidence import verify_fit
    approved(fitted['manifest'], scoring=True)
    verify_fit(fitted)
    require(sys.implementation.name == 'cpython' and platform.python_version() == '3.13.18', 'RNG drift')
    raw = inventory.read_bytes()
    require(sha256(raw).hexdigest() == LEDGER, 'Unrecognized membership ledger')
    ledger, inv = json.loads(raw), proof()['inventory']
    denied, trained = set(ledger['denied']), set(ledger['training_exposure'])
    same(audit.inventory(denied), inv['denied'], 'Exclusion drift')
    same(audit.inventory(trained), inv['history']['trained'], 'Exposure drift')
    used, groups = set(), {}
    for task in design.QUESTIONS:
        rng = random.Random(f'14F:17200:{task}')
        groups[task], count = audit.draw(task, rng, denied, trained, used, 256, 1_000_000)
        require(count == proof()['reservation']['tasks'][task]['attempts'], 'Draw drift')
    # Exact canonical equality recovers the independently validated audit witness.
    return canonical_bytes(check(groups))
