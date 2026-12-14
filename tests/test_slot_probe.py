from time import monotonic

import pytest
import torch

from scripts import slot_probe, slot_stats
from trashpanda.cognition.config import Config
from trashpanda.cognition.interfaces import Slots
from trashpanda.cognition.training import System, weight_hash


def test_splice_keeps_common_mask_and_uses_whole_rows():
    valid = torch.tensor([[True, True, True, False]] * 2)
    ref = Slots(torch.tensor([[[1.], [2.], [3.], [0.]], [[4.], [5.], [6.], [0.]]]), valid)
    x = Slots(torch.zeros_like(ref.values), valid)
    assert slot_probe.splice(x, ref, True, False).values[0, :, 0].tolist() == [1, 0, 0, 0]
    assert slot_probe.splice(x, ref, False, True).values[0, :, 0].tolist() == [0, 5, 6, 0]
    with pytest.raises(ValueError):
        slot_probe.splice(Slots(x.values, ~valid), ref, True, False)


def test_field_scores_distinguish_binding_order_and_duplicates():
    gold = [[1, 6, 7, 22, 6, 22], [1, 7, 8, 23, 6, 23]]
    scores = slot_stats.field_scores(gold, gold[::-1])
    assert scores['fact_bag'] == 1 and scores['fact_ordered'] == 0
    reassigned = [r[:] for r in gold]
    reassigned[0][2], reassigned[1][2] = 8, 7
    scores = slot_stats.field_scores(gold, reassigned)
    assert scores['operand_bag'] == 1 and scores['fact_bag'] == 0
    scores = slot_stats.field_scores(gold, [gold[0]] * 2)
    assert scores['fact_bag'] == scores['operand_bag'] == .5
    with pytest.raises(ValueError):
        slot_stats.field_scores(gold, [gold[0]])


def test_artificial_batch_runs_without_model_changes():
    torch.set_num_threads(1)
    words = ['<pad>', '<bos>', '<eos>', '<unk>', 'e0', 'e1']
    system = System(Config(), {'en': words, 'es': words}).eval()
    before = weight_hash(system)
    rows = [dict(world=str(i), group='chain', depth=2, template=0, answer='e1',
                 fields=[[1, 6, 8, 22, 6, 22], [1, 8, 7, 23, 6, 23]],
                 text={'en': 'e0', 'es': 'e0'}) for i in range(16)]
    run = slot_probe.measure(system, rows, monotonic()+30)
    assert run['weights'] == before == weight_hash(system)
    assert run['rows'][-1]['donor'] == '0'
    assert set(run['rows'][0]['answers']) == set(slot_probe.PATHS)
    runs = [dict(run, seed=i) for i in range(3)]
    summary = slot_stats.summarize(rows, runs)
    assert summary['groups']['chain']['contrasts']['early_gain']['clusters'] == 16
    with pytest.raises(TimeoutError):
        slot_probe.measure(system, rows, monotonic()-1)
    with pytest.raises(ValueError):
        slot_stats.summarize(rows, runs[:-1])
