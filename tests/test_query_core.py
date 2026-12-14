import torch
import pytest
from trashpanda.cognition.training import System, weight_hash
from trashpanda.cognition.config import Config
from scripts.query_core import schedule, fit, predict
from scripts.query_stats import score


def example():
    task = dict(family='variables', instructions=[['set','e0','v0'], ['set','e1','v1']])
    return [dict(task, target=t) for t in ['e0','e1']]


def test_schedules_and_paired_score():
    a, b = example()
    assert schedule([[a,b],[b,a]], 'repeat') == [a,a,b,b]
    assert schedule([[a,b],[b,a]], 'paired') == [a,b,b,a]
    assert score([a,b], ['v0','v0'])['accuracy'] == .5
    assert score([a,b], ['v0','v0'])['both'] == 0
    assert score([a,b], ['v0','v1'])['both'] == 1
    with pytest.raises(ValueError):
        score([a,a], ['v0','v0'])


def test_only_core_changes():
    torch.set_num_threads(1)
    words = ['<pad>', '<bos>', '<eos>', '<unk>', 'v0', 'v1']
    system = System(Config(), {'en': words, 'es': words}).eval()
    before = {k: weight_hash(m) for k, m in system.named_children()}
    report = fit(system, [[example()]], 'paired')
    assert {k for k, m in system.named_children() if before[k] != weight_hash(m)} == {'core', 'core_heads'}
    assert len(predict(system, [example()])[0]) == 2
    assert weight_hash(system) == report['weights']
