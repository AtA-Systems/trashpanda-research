import json
from types import SimpleNamespace

import pytest

from scripts import run_fidelity as runner


def test_frozen_runner_files():
    plan = json.loads(runner.PLAN.read_bytes())
    for name, sha in plan['files'].items():
        assert runner.digest(runner.worlds.ROOT / name) == sha


def test_restore_requires_all_three_matching_archives(tmp_path, monkeypatch):
    archives = [tmp_path / str(i) for i in range(3)]
    expected = []
    for seed, path in enumerate(archives):
        path.write_text(str(seed))
        expected.append(dict(seed=seed, checkpoint_sha256=runner.digest(path), checkpoint_id=str(seed)))
    with pytest.raises(ValueError, match='distinct'):
        runner.restore([archives[0]] * 3, tmp_path, expected)
    monkeypatch.setattr(runner, 'unpack_verified', lambda src, dest, receipt: src)
    monkeypatch.setattr(runner.preflight, 'verify_checkpoints', lambda paths, items: None)
    assert runner.restore(archives[::-1], tmp_path, expected) == archives


def test_all_validation_seeds_precede_test_and_no_overwrite(tmp_path, monkeypatch):
    checkpoints = [dict(seed=i, checkpoint_id=i) for i in range(3)]
    seen = []
    def load(i):
        system = SimpleNamespace(config=SimpleNamespace(seed=i, device='cuda'))
        return system, None, {'stage': None}, None, i
    def measure(system, rows, deadline):
        seen.append((rows[0], system.config.seed))
        return dict(weights='same', seconds=1)
    monkeypatch.setattr(runner, 'checkpoint_system', load)
    monkeypatch.setattr(runner, 'seed_everything', lambda seed: None)
    monkeypatch.setattr(runner.study, 'measure', measure)
    monkeypatch.setattr(runner.stats, 'summarize', lambda rows, runs: {})
    args = range(3), {'validation': ['v'], 'test': ['t'] * 8}, {'checkpoints': checkpoints}
    with pytest.raises(TimeoutError, match='Insufficient'):
        runner.evaluate(*args, tmp_path / 'partial', runner.time.monotonic() + 5)
    assert seen == [('v', i) for i in range(3)]
    assert not (tmp_path / 'partial/complete.json').exists()
    seen.clear()
    out = tmp_path / 'final'
    runner.evaluate(*args, out, runner.time.monotonic() + 90)
    assert seen == [(split, seed) for split in 'vt' for seed in range(3)]
    assert len(json.loads((out / 'complete.json').read_bytes())['files']) == 8
    with pytest.raises(FileExistsError):
        runner.evaluate(*args, out, runner.time.monotonic() + 90)
