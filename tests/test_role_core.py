from copy import deepcopy
import random

import pytest
import torch
from trashpanda.cognition import tasks
from trashpanda.cognition.config import Config
from trashpanda.cognition.training import System, pad_fields, weight_hash
from scripts import query_core, query_data, role_core, role_stats


def test_equal_masks_and_lossless_roles():
    pair = query_data.sample(random.Random(1), 'graph')
    fields = pad_fields([tasks.structured_rows(t,32) for t in pair],32)
    mixed, separate = [role_core.layout(fields,a) for a in role_core.ARMS]
    assert torch.equal(mixed[:,:,0], separate[:,:,0])
    assert torch.equal(mixed[:,:16], fields[:,:16])
    assert torch.equal(separate[0,:16],separate[1,:16])
    assert not torch.equal(separate[0,16:],separate[1,16:])
    assert not separate[:,:16,4:].any() and not mixed[:,16:,4:].any()
    assert torch.equal(torch.cat([separate[:,:16,:4],separate[:,16:,4:]],2),fields[:,:16])
    with pytest.raises(ValueError):
        role_core.layout(mixed, 'mixed')


def test_equal_counts_and_execution():
    torch.set_num_threads(1)
    words = ['<pad>', '<bos>', '<eos>', '<unk>', 'e0', 'e1']
    base = System(Config(), {'en':words,'es':words}).eval()
    pair = query_data.sample(random.Random(1), 'graph')
    for arm in role_core.ARMS:
        model = role_core.configure(deepcopy(base),arm)
        assert role_core.counts(base) == role_core.counts(model)
        seal = query_core.fit(model, [[pair]], 'paired')
        pred = role_core.predict(model, [pair+pair])[0]
        assert seal['weights'] == weight_hash(model)
        assert len(pred) == 4 and len(pred[0]['states']) == 8


def test_state_and_answer_distinct():
    a,b = query_data.sample(random.Random(2), 'graph')
    quartet = [a,b,b,a]
    predictions = []
    for t in quartet:
        answer, states = tasks.execute(t)
        predictions.append(dict(answer=answer, states=states+['unknown']*6))
    predictions[0]['answer'] = None
    scores = role_stats.score(quartet, predictions)
    assert scores['branch'] == scores['terminal'] == 1
    assert scores['both'] == scores['terminal_and_answer'] == 0
