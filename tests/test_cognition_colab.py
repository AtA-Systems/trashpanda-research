"""Off-VM transfer integrity for the bounded Colab runner (no network)."""
import hashlib
import importlib.util
from pathlib import Path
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
