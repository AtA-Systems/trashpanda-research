from copy import deepcopy
import random

import pytest
import torch
from trashpanda.cognition import tasks
from trashpanda.cognition.config import Config
from trashpanda.cognition.training import System, weight_hash
from scripts import capacity_core as core, capacity_stats as stats, role_data


def test_swap_and_seal():
    torch.set_num_threads(1)
    words = ['<pad>','<bos>','<eos>','<unk>','e0','e1']
    base = System(Config(),{'en':words,'es':words})
    rng = random.Random(97)
    batch = [role_data.sample(rng,g,False) for g in role_data.GROUPS[:4]]
    seals = {}
    for width in (32,48):
        model = core.initialize(deepcopy(base),width,97)
        clone = core.initialize(deepcopy(base),width,97)
        assert weight_hash(model) == weight_hash(clone)
        assert core.count_flops(clone,batch) > 0
        report = core.fit(model,[batch]*2,[1,2],lambda i,m:seals.update({i:weight_hash(m)}))
        assert seals[1] != seals[2] == report['checkpoints']['2']['weights']
        assert model.config.wire == base.config.wire and core.endpoints(model) == core.endpoints(base)
        with pytest.raises(ValueError):
            core.predict(model,batch)
        pred = core.predict(model.requires_grad_(False).eval(),batch)
        assert len(pred) == 4 and all(len(p[0]['answer']) == 8 for p in pred)
        assert weight_hash(model) == seals[2]


def test_answer_loss_vs_state_readout():
    pair = role_data.sample(random.Random(7),'early',True)
    records = []
    for task in pair:
        answer,trace = tasks.execute(task)
        records.append(dict(state=trace+['unknown']*6, slot=[answer]*8,answer=[answer]*7+[None]))
    result = stats.score(pair,records)
    assert result['state2'] == result['early_loss'] == result['slot_not_answer'] == 1
    assert result['late_gain'] == result['both'] == 0
    with pytest.raises(ValueError):
        stats.score(pair,records[:1])
