import copy

import pytest

from scripts import cognition_evaluation_resume as resume
from trashpanda.provenance.core import ProvenanceError, canonical_bytes, parse_json


def report(total):
    return {'schema': 'trashpanda.cognition.baseline.v1', 'seed': 0,
            'cost': {'training_flops': total, 'parameters': 6312192}}


@pytest.mark.parametrize('updates', [43200, 43800, 44000, 44100])
def test_real_wall_totals_encode_exactly_without_mutating_input(updates):
    value = report(256462258176 * updates)
    original = copy.deepcopy(value)
    with pytest.raises(ProvenanceError, match='integer outside JSON interoperability'):
        canonical_bytes(value)
    recovered = parse_json(canonical_bytes(resume.report_numbers(value)))
    assert type(recovered['cost']['training_flops']) is float
    assert int(recovered['cost']['training_flops']) == value['cost']['training_flops']
    assert recovered == value
    assert value == original
    assert type(value['cost']['training_flops']) is int


def test_parameter_budget_and_existing_bytes_unchanged():
    value = report(256462258176 * 22000)
    assert resume.report_numbers(value) is value
    assert canonical_bytes(resume.report_numbers(value)) == canonical_bytes(value)


@pytest.mark.parametrize('value', [2**53 + 1, 10**400])
def test_never_round_unrepresentable_totals(value):
    with pytest.raises(ValueError, match='without rounding'):
        resume.report_numbers(report(value))


def test_does_not_relax_provenance_or_other_fields():
    value = report(1)
    value['cost']['parameters'] = 2**53 + 1
    with pytest.raises(ProvenanceError):
        canonical_bytes(resume.report_numbers(value))
    other = {'schema': 'other', 'cost': {'training_flops': 2**54}}
    assert resume.report_numbers(other) is other


def test_training_is_prohibited():
    with pytest.raises(RuntimeError, match='prohibited'):
        resume.no_training()


@pytest.mark.parametrize('state', [None, {'complete': False},
                                  {'complete': True, 'plan': 'wrong', 'seed': 0, 'retrieval': True}])
def test_restore_refuses_incomplete_or_incompatible_states(monkeypatch, tmp_path, state):
    monkeypatch.setattr(resume.worker, 'restore_boundary', lambda *args: state)
    with pytest.raises(ValueError):
        resume.restore_only({}, {'seed': 0}, tmp_path, tmp_path, tmp_path, True, 0)
