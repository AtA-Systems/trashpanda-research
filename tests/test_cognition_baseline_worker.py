from pathlib import Path

import pytest
import torch

from scripts import cognition_baselines as worker
from trashpanda.cognition import baseline
from trashpanda.cognition.config import Config
from trashpanda.cognition.data import load, prepare
from trashpanda.config import ModelConfig
from trashpanda.data import SequenceReader
from trashpanda.provenance import verify_bundle
from trashpanda.train import train

pytestmark = pytest.mark.unit


def test_native_export_and_drive_archive_restore_are_consistent(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    source, folder, drive = (tmp_path / p for p in ('source', 'trajectory', 'drive'))
    prepare(source, Config())
    _, vocabulary, _ = load(source)
    baseline.prepare_baseline(source, folder / 'prepared', retrieval=True, context_length=32)
    tok = baseline.tokenizer(vocabulary)
    config = baseline.configuration(ModelConfig(len(tok), 1, 32, 64, 32, 4), seed=0, device='cpu',
                                    output=folder / 'native', max_updates=2, batch=4, microbatch=2, interval=1)
    dataset = SequenceReader(folder / 'prepared/tokens')
    partial = train(config, dataset, tokenizer=tok, max_steps=1)
    selected = worker.selected_export(partial.model, tok, config, partial.checkpoint, folder, 1)
    assert partial.model.config.use_cache is False
    assert verify_bundle(selected['export']).ok
    state = dict(updates=1, checkpoint=str(partial.checkpoint), checkpoint_sha256=worker.digest(partial.checkpoint),
                 best={'parameter': selected, 'wall': selected}, complete=False)
    worker.publish_boundary(folder, drive, state)
    prior = (drive / 'latest.json').read_bytes()
    with monkeypatch.context() as patch:
        patch.setattr(worker, 'publish_file', lambda *args: (_ for _ in ()).throw(OSError('lost transport')))
        with pytest.raises(OSError):
            worker.publish_boundary(folder, drive, state)
    assert (drive / 'latest.json').read_bytes() == prior
    restored = worker.restore_boundary(folder, drive)
    assert restored['updates'] == 1 and restored['best'] == state['best']
    resumed = train(config, SequenceReader(folder / 'prepared/tokens'), tokenizer=tok, resume=restored['checkpoint'])
    from dataclasses import replace
    full = train(replace(config, runtime=replace(config.runtime, output_dir=str(tmp_path / 'full'))),
                 dataset, tokenizer=tok)
    assert all(torch.equal(a, b) for a, b in zip(resumed.model.parameters(), full.model.parameters()))


def test_bounded_trajectory_selects_only_eligible_validation_boundaries(tmp_path):
    from dataclasses import asdict
    import time
    torch.set_num_threads(1)
    source = tmp_path / 'source'
    prepare(source / 'data', Config())
    _, vocabulary, _ = load(source / 'data')
    model = ModelConfig(len(baseline.tokenizer(vocabulary)), 1, 32, 64, 192, 4)
    plan = dict(model=asdict(model), max_updates=1000, parameter_updates=2,
                validation_every=1, persist_every=5)
    entry = dict(seed=0, execution_seconds=1.5)
    root, drive = tmp_path / 'run', tmp_path / 'drive'
    root.mkdir()
    ticks = iter((0., 1., 1., 2.))
    state = worker.run_trajectory(plan, entry, source, root, drive, True, time.time() + 600,
                                  device='cpu', clock=lambda: next(ticks))
    assert state['complete'] and state['updates'] >= 2 and state['elapsed'] >= 1.5
    assert set(state['best']) == {'parameter', 'wall'}
    for budget, selected in state['best'].items():
        eligible = [h for h in state['history'] if h['update'] <= 2] if budget == 'parameter' else [
            h for h in state['history'] if h['elapsed'] <= 1.5]
        best = min(eligible, key=lambda h: (h['validation_loss'], h['update']))
        assert selected['update'] == best['update'] and selected['loss'] == best['validation_loss']
    assert len(list((drive / 'seed-0-retrieval').glob('boundary-*.tar.gz'))) <= 2
    restored = worker.run_trajectory(plan, entry, source, root, drive, True, time.time() + 600, device='cpu')
    assert restored == state
