import pytest
import torch

from scripts.e14_profile import endpoints, STAGES, trace


def test_shared_prefix_and_block_rounding():
    blocks = dict.fromkeys(STAGES, 100)
    blocks['S'] = 61
    result = endpoints(blocks)
    assert result['physical_P'] == 22500*100 - 2500*39
    assert result['arms']['J']['C_steps'] == 15000
    for arm, row in result['arms'].items():
        assert row['C_steps'] % 4 == 0
        assert row['C_flops'] <= result['cap'] < row['C_flops'] + blocks[arm]
    for invalid in [0, -1, 200000, 80000]:
        with pytest.raises(ValueError):
            endpoints(dict(blocks, S=invalid))


def test_count_frozen_path():
    a = torch.ones(3, 4, requires_grad=True)
    b = torch.ones(4, 5)
    assert trace(lambda: (a @ b).sum().backward())[0] == 2 * 2 * 3 * 4 * 5
    with pytest.raises(ValueError):
        trace(lambda: a.sum())


def test_published_accounting():
    import json
    from pathlib import Path
    result = json.loads(Path('reports/cognition/e14a/cpu.json').read_bytes())
    blocks = {}
    for stage, row in result['stages'].items():
        assert set(row['routes']) == {'en-en', 'en-es', 'es-en', 'es-es'}
        for record in row['routes'].values():
            assert record['flops'] == sum(record['ops'].values()) > 0
        blocks[stage] = sum(r['flops'] for r in row['routes'].values())
    assert result['blocks'] == blocks
    assert result['endpoints'] == endpoints(blocks)
