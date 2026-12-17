"""Synthetic fixtures and public digests only; no historical panels or real reservation."""
from hashlib import sha256
import json
from pathlib import Path
import random

import pytest

from scripts import e14f_audit as audit, e14f_export_ids as export, query_data, role_data
from trashpanda.provenance.core import canonical_bytes


@pytest.mark.parametrize('task', ['one', 'early', 'late', 'variables'])
def test_opaque_identity_matches_pinned_canonicalization(task):
    rng = random.Random(73)
    pair = role_data.sample(rng, task, False)
    fixture = role_data.intervene(rng, pair)
    assert export.encode(fixture) == canonical_bytes(fixture)
    for row in fixture:
        expected = query_data.fact_id(row)
        assert export.identity(row) == expected
        row['instructions' if task == 'variables' else 'edges'].reverse()
        assert export.identity(row) == expected
    assert set(audit.tokens(fixture)) == {'en', 'es'}


def test_custodian_rejects_wrong_count_digests_and_identity_collapse():
    worlds = {k: [] for k in ('one', 'early', 'late', 'variables')}
    # Only exercise projection/serialization here; these are not real task samples.
    for g, rows in worlds.items():
        for n in range(256):
            a, r, i = [dict(family='graph', edges=[[g, n, j]]) for j in range(3)]
            rows.append([a, a, r, i])

    def reference():
        return {k: dict(accepted=256, sha256=sha256(b''.join(canonical_bytes(row)+b'\n'
                for row in rows)).hexdigest()) for k, rows in worlds.items()}

    ref = reference()
    ids = json.loads(export.project(worlds, ref))
    assert ids == sorted(set(ids)) and len(ids) == 3072
    worlds['one'][1] = worlds['one'][0]
    with pytest.raises(ValueError):
        export.project(worlds, ref)
    with pytest.raises(ValueError):
        export.project(worlds, reference())
    worlds['one'].pop()
    with pytest.raises(ValueError):
        export.project(worlds, reference())
    with pytest.raises(ValueError, match='custody'):
        audit.export_ids(export.encode(ids))


def test_rejection_consumes_complete_proposal_and_preserves_draw_order():
    source = random.Random(246)
    rows = [role_data.intervene(source, role_data.sample(source, 'variables', True)) for _ in range(4)]
    blocked = {query_data.fact_id(rows[0][0]), query_data.fact_id(rows[1][3])}
    trained = {query_data.fact_id(rows[2][0]), query_data.fact_id(rows[3][2])}
    with pytest.raises(ValueError, match='BLOCKED'):
        audit.draw('variables', random.Random(246), blocked, trained, set(), 1, 3)
    rng = random.Random(246)
    used = set()
    assert audit.draw('variables', rng, blocked, trained, used, 1, 4) == ([rows[3]], 4)
    assert rng.getstate() == source.getstate() and len(used) == 3


def test_one_hop_never_draws_or_pads_an_edit(monkeypatch):
    def forbidden(*args):
        raise AssertionError('Unexpected edits')
    monkeypatch.setattr(role_data, 'intervene', forbidden)
    used = set()
    rows, _ = audit.draw('one', random.Random(583), set(), set(), used, 3, 10)
    assert len(used) == 3 and [len(row) for row in rows] == [2]*3


def test_public_commitment_and_exposure_denominators():
    root = Path(__file__).resolve().parents[1]/'reports/cognition'
    raw = (root/'e14f/reservation.json').read_bytes()
    assert sha256(raw).hexdigest() == '9db9b3e2771b994e88bba5fea5508e258f524bfd49d52ef3afbe6ee335d7baa0'
    evidence = json.loads(raw)
    assert evidence['design_sha256'] == audit.PLAN == audit.e14_lock.digest(audit.e14f_design.design())
    inv = evidence['inventory']
    assert inv['history'] == json.loads((root/'e14a/support-v2.1.json').read_bytes())['history']
    assert inv['export'] == dict(count=3072, sha256=audit.EXPORT)
    assert inv['denied']['count'] == 17533 + 16896 + 89728
    result = evidence['reservation']
    assert evidence['feasible'] and evidence['commitment'] == audit.digest(result)
    assert result['historical_collisions'] == 0 and result['facts']['count'] == 2560
    cells = result['tasks']
    assert set(cells) == set(audit.e14f_design.QUESTIONS)
    assert all(t['accepted'] == 256 and 256 <= t['attempts'] <= 1_000_000 for t in cells.values())
    for task in ('early', 'late'):
        assert not any(cells[task]['exposed'].values())
    assert cells['one']['exposed'] == {'base': 256}
    strata = cells['variables']['edit_exposure']
    assert sum(strata.values()) == 256
    assert cells['variables']['exposed'] == dict(base=0, relevant=strata['both']+strata['relevant_only'],
                                                irrelevant=strata['both']+strata['irrelevant_only'])


def test_provenance_failure_precedes_sampling(tmp_path, monkeypatch):
    def forbidden(*args):
        raise AssertionError('Unexpected sample or historical reservation')
    monkeypatch.setattr(role_data, 'sample', forbidden)
    monkeypatch.setattr(audit.e14_data, 'reserve', forbidden)
    bogus = tmp_path/'bad.ids'
    bogus.write_text('[]')
    with pytest.raises(ValueError, match='custody'):
        audit.ledger(tmp_path/'absent', bogus)
