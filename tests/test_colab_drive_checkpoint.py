from pathlib import Path

import pytest

from scripts.colab_drive_checkpoint import digest, publish, verify

pytestmark = pytest.mark.unit


def test_publish_and_verify(tmp_path):
    source = tmp_path / 'source.tar.gz'
    source.write_bytes(b'checkpoint')
    expected = digest(source)
    destination = tmp_path / 'drive' / 'boundary.tar.gz'
    receipt = publish(source, expected, destination)
    assert receipt == verify(destination, expected)
    assert destination.read_bytes() == b'checkpoint'
    destination.write_bytes(b'tampered')
    with pytest.raises(ValueError, match='receipt|hash'):
        verify(destination, expected)


def test_failed_copy_does_not_replace_published_boundary(tmp_path):
    destination = tmp_path / 'boundary.tar.gz'
    destination.write_bytes(b'prior')
    source = tmp_path / 'source.tar.gz'
    source.write_bytes(b'next')
    with pytest.raises(ValueError, match='Source'):
        publish(source, 'wrong', destination)
    assert destination.read_bytes() == b'prior'
