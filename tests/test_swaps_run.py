import time

import pytest
import torch

from scripts import interchangeable_bits as bits
from scripts.swaps import run


@pytest.mark.parametrize('name', run.STUDIES)
def test_every_pilot_resumes_from_serialized_state(name, tmp_path):
    torch.set_num_threads(1)
    study = run.experiment(name)
    specs = study.specs(run.PILOT)
    assert len({s['id'] for s in specs}) == len(specs)
    assert all(s['steps'] % 100 == 0 for s in specs)
    inputs = {s['id']: {split: bits.data_digest(study.data(s, split)) for split in run.SPLITS}
              for s in specs}
    fixture = dict(specs=specs, inputs=inputs)
    deadline = time.time() + 600
    states = run.train(study, fixture, 'cpu', deadline, 'initial')
    payload = run.pack(dict(states=states, plan='test', seed=run.PILOT))
    assert len(payload) < 10 * 1024**2
    storage = run.Artifacts(tmp_path)
    storage.put('boundary', payload)
    stored = storage.get('boundary')
    with pytest.raises(ValueError, match='identity'):
        run.unpack(stored, 'wrong', run.PILOT)
    run.train(study, fixture, 'cpu', deadline, 'resume', run.unpack(stored, 'test', run.PILOT))
    with pytest.raises(ValueError, match='conflict'):
        storage.put('boundary', b'changed')
    (tmp_path / 'boundary').write_bytes(b'corrupted')
    with pytest.raises(ValueError, match='digest'):
        storage.get('boundary')
