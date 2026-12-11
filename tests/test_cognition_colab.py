"""Off-VM transfer integrity for the bounded Colab runner (no network)."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import tarfile

import pytest

from trashpanda.provenance.core import build_bundle_manifest

pytestmark = pytest.mark.unit
spec = importlib.util.spec_from_file_location('cognition_colab', Path(__file__).resolve().parents[1] / 'scripts/cognition_colab.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_downloaded_checkpoint_integrity(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'payload.txt').write_text('fixture')
    manifest = build_bundle_manifest(source, artifact_type='fixture', records=())
    archive = tmp_path / 'checkpoint.tar.gz'
    with tarfile.open(archive, 'w:gz') as tar:
        tar.add(source, arcname='checkpoint/boundary')
    receipt = {'sha256': runner.digest(archive), 'artifact': manifest['artifact_id']}
    path = runner.unpack_verified(archive, tmp_path / 'downloaded', receipt)
    assert (path / 'payload.txt').read_text() == 'fixture'
    with pytest.raises(ValueError, match='hash mismatch'):
        runner.unpack_verified(archive, tmp_path / 'bad-hash', receipt | {'sha256': 'wrong'})
    with pytest.raises(ValueError, match='provenance'):
        runner.unpack_verified(archive, tmp_path / 'bad-id', receipt | {'artifact': 'wrong'})


def test_archive_cannot_escape_or_link(tmp_path):
    for name, link in (('../escape', False), ('checkpoint/link', True)):
        archive = tmp_path / 'bad.tar.gz'
        with tarfile.open(archive, 'w:gz') as tar:
            member = tarfile.TarInfo(name)
            if link:
                member.type = tarfile.SYMTYPE
                member.linkname = '/etc/passwd'
            tar.addfile(member)
        with pytest.raises(ValueError, match='archive|Archive'):
            runner.unpack_verified(archive, tmp_path / f'out-{link}', {'sha256': runner.digest(archive)})
    assert not (tmp_path / 'escape').exists()


def test_recovery_archive_restores_original_remote_layout(tmp_path):
    local = tmp_path / 'seed-0' / 'boundary-01-00800'
    checkpoint = local / 'checkpoint' / 'boundary-01-00800'
    data = local / 'data'
    checkpoint.mkdir(parents=True)
    data.mkdir()
    (checkpoint / 'model.safetensors').write_text('weights')
    (data / 'manifest.json').write_text('{}')
    state = {'seeds': {'0': {
        'artifact': 'artifact-id', 'stage': 'core', 'update': 800,
        'checkpoint': '/content/tp77/seed-0/boundary-01-00800',
        'archive': '/content/tp77/seed-0/boundary-01-00800.tar.gz',
        'local_checkpoint': str(checkpoint)}}}
    archive = tmp_path / 'recovery.tar.gz'
    runner.recovery_archive(state, archive)
    restored = tmp_path / 'restored'
    restored.mkdir()
    with tarfile.open(archive) as tar:
        tar.extractall(restored, filter='data')
    receipt = json.loads((restored / 'seed-0' / 'receipt.json').read_bytes())
    assert receipt['checkpoint'] == '/content/tp77/seed-0/boundary-01-00800'
    assert (restored / 'seed-0' / 'boundary-01-00800' / 'model.safetensors').read_text() == 'weights'
    assert (restored / 'seed-0' / 'data' / 'manifest.json').exists()
    assert (restored / 'seed-0' / 'restored-boundary-01-00800.tar.gz').exists()


@pytest.mark.parametrize('error', [
    RuntimeError('client_loop: send disconnect: Broken pipe'),
    RuntimeError('Already-active SSH session (HTTP 429)'),
    subprocess.TimeoutExpired(['colab'], 60),
])
def test_transport_failures_are_retryable(error):
    assert runner.transient_transport(error)
    assert not runner.transient_transport(RuntimeError('non-finite training loss'))


def test_session_status_retries_transient_timeout(monkeypatch):
    calls = []
    def status(*args, **kwargs):
        calls.append(1)
        if len(calls) < 3:
            raise subprocess.TimeoutExpired(args[0], kwargs['timeout'])
        return subprocess.CompletedProcess(args[0], 0, '[owned] ready', '')
    monkeypatch.setattr(runner.subprocess, 'run', status)
    monkeypatch.setattr(runner.time, 'sleep', lambda _: None)
    assert runner.session_active('owned')
    assert len(calls) == 3


def test_progress_report_summarizes_latest_boundaries(monkeypatch):
    monkeypatch.setattr(runner, 'session_active', lambda session: session == 'owned')
    state = {'status': 'running', 'segments': [{}, {}], 'recoveries': [{}],
             'seeds': {'0': {'stage': 'core', 'update': 800, 'counters': {'updates': 2800}}}}
    report = runner.progress_report(state, 'owned', True)
    assert report | {'at': 0} == {
        'at': 0, 'status': 'running', 'session': 'owned', 'session_active': True,
        'supervisor_alive': True, 'segments': 2, 'recoveries': 1,
        'seeds': {'0': {'stage': 'core', 'update': 800, 'updates': 2800}}}
