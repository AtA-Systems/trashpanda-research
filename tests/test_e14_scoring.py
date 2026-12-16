"""Synthetic panels only: no historical replay, sealed manifest or model checkpoints."""
import gzip
from hashlib import sha256
import json

import pytest
import torch

from scripts import d13_data, e14_data as data, e14_scoring as scoring
from trashpanda.cognition import tasks
from trashpanda.provenance.core import canonical_bytes


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    monkeypatch.setattr(data, 'SEEDS', dict(test=198001, validation=198002, train=198003))
    counts = {s: dict.fromkeys(data.TRAIN, 256 if s == 'test' else 1) for s in data.COUNTS}
    reserve = data.reserve
    worlds = {g: [] for g in scoring.GROUPS}
    observed = []
    reserve(set(), set(), counts, observer=lambda split, *_: observed.append(split),
            test_collector=lambda g, q, flags: worlds[g].append(q))
    assert set(observed) == {'validation', 'en', 'es'} and len(observed) == 12
    trained = {data.fact_id(worlds[g][w][q]) for g, w, q in [
        ('one', 255, 0), ('one', 0, 3), ('variables', 0, 2),
        ('variables', 1, 2), ('variables', 1, 3)]}
    history = dict(scored=set(), trained=trained, d13=set())
    monkeypatch.setattr(data, 'history', lambda: tuple(history.values()))
    monkeypatch.setattr(data, 'reserve', lambda blocked, trained, **kw:
                        reserve(blocked, trained, counts, **kw))
    reference = data.reserve(set(), trained)
    reference.update(seeds=data.SEEDS, history={
        k: dict(count=len(v), sha256=sha256(canonical_bytes(sorted(v))).hexdigest())
        for k, v in history.items()})
    support = tmp_path / 'synthetic.json'
    monkeypatch.setattr(scoring, 'SUPPORT', support)
    support.write_text(json.dumps(reference))
    path = tmp_path / 'synthetic.gz'
    scoring.prepare(path)
    panel = scoring.load(path)
    assert panel['worlds'] == worlds
    return path, panel


def test_replay_and_integrity(synthetic):
    path, panel = synthetic
    first = path.read_bytes()
    scoring.prepare(path)
    assert first == path.read_bytes()
    masks = panel['exposures']
    assert masks['one']['base'] == '8' + '0' * 63
    assert masks['one']['irrelevant'] == '0' * 63 + '1'
    assert masks['variables']['relevant'] == '0' * 63 + '3'
    assert masks['variables']['irrelevant'] == '0' * 63 + '2'
    masks['variables']['irrelevant'] = f'{4:064x}'
    with gzip.open(path, 'wt') as f:
        json.dump(panel, f)
    with pytest.raises(ValueError, match='strata'):
        scoring.load(path)
    panel['worlds']['early'].reverse()
    masks['variables']['irrelevant'] = f'{2:064x}'
    with gzip.open(path, 'wt') as f:
        json.dump(panel, f)
    with pytest.raises(ValueError, match='digest'):
        scoring.load(path)
    reference = json.loads(scoring.SUPPORT.read_text())
    reference['pools']['en']['one']['accepted'] = 0
    scoring.SUPPORT.write_text(json.dumps(reference))
    with pytest.raises(ValueError, match='Reservation'):
        scoring.prepare(path)


def test_terminal_score(synthetic, monkeypatch):
    _, panel = synthetic
    model = torch.nn.Sequential(torch.nn.Identity())
    model.arm = 'S'
    model[0].eval()
    rows = [t for g in scoring.GROUPS for q in panel['worlds'][g] for t in q]
    gold = [tasks.execute(t)[0] for t in rows]
    execute = tasks.execute
    generated = False

    def generate(m, inputs, size, *, optimized):
        nonlocal generated
        assert not generated and inputs == rows and size == 512 and optimized
        assert not torch.is_grad_enabled() and not any(x.training for x in m.modules())
        outputs = {}
        for src, dst in scoring.ROUTES:
            out = [(d13_data.answer(symbol, dst), False) for symbol in gold]
            out[0] = (gold[0], False)  # ID only
            out[2] = (out[2][0], True)  # exhaustion overrides canonical text
            if (src, dst) == ('es', 'en'):
                out[-3] = out[-4]  # canonical but wrong B
            outputs[src, dst] = out
        generated = True
        return outputs

    def solve(row):
        assert generated
        return execute(row)

    monkeypatch.setattr(tasks, 'execute', solve)
    monkeypatch.setattr(scoring.e14_validation, 'generate', generate)
    result = scoring.score(model, panel)
    assert model.training and not model[0].training
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result['exposures'] == panel['exposures']
    for src, dst in scoring.ROUTES:
        route = f'{src}-{dst}'
        cell = result['cells']['one'][route]
        assert (cell['paired'], cell['all_four'], cell['a_relevant'], cell['a_irrelevant']) == (256, 255, 255, 256)
        assert (cell['form'], cell['exhausted']) == (1022, 1)
        assert cell['bits']['paired'] == 'f' * 64
        assert cell['bits']['all_four'] == cell['form_bits']['a'] == cell['form_bits']['relevant'] == 'f' * 63 + 'e'
        assert cell['exhausted_bits']['relevant'] == '0' * 63 + '1'
        last = result['cells']['variables'][route]
        assert last['form'] == 1024
        assert last['bits']['paired'] == ('7' if route == 'es-en' else 'f') + 'f' * 63
    monkeypatch.setattr(scoring.e14_validation, 'generate', lambda *a, **kw: {})
    with pytest.raises(ValueError, match='Incomplete'):
        scoring.score(model, panel)
    assert model.training and not model[0].training
