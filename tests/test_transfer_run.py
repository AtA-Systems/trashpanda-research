import time

import pytest
import torch

from scripts import interchangeable_bits as bits
from scripts.swaps import run, transfer, transfer_run as worker


def test_frozen_pilot_and_restored_optimizer(tmp_path):
    torch.set_num_threads(1)
    plan = worker.freeze()
    assert plan['shared_ceiling_seconds'] == 14400
    pid = bits.identity(plan)
    for seed in run.SEEDS:
        config = plan['runs'][str(seed)]
        test = transfer.test_data(seed)
        assert bits.data_digest(test) == config['test']
        assert set(test['y'].tolist()) == set(config['heldout'])
        assert set(config['support']).isdisjoint(config['heldout'])
    fixture = plan['runs']['97']
    deadline = time.time() + 600
    states = run.train(transfer, fixture, 'cpu', deadline, 'initial')
    storage = run.Artifacts(tmp_path)
    storage.put('boundary', run.pack(dict(seed=97, plan=pid, states=states)))
    saved = run.unpack(storage.get('boundary'), pid, 97)
    run.train(transfer, fixture, 'cpu', deadline, 'resume', saved)
    with pytest.raises(ValueError, match='deadline'):
        worker.execute(plan, 'initial', storage, time.time() + 15000)
