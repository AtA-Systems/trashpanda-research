from copy import deepcopy
from time import monotonic

import pytest
import torch

from scripts.fidelity import controls, preflight, stats, study
from trashpanda.cognition.config import Config
from trashpanda.cognition.training import System, weight_hash


def fixture():
    # Artificial prompts; not an evaluation split or a trained checkpoint.
    tokens = {lang: ['<pad>', '<bos>', '<eos>', '<unk>', 'e0', 'e1', 'e2'] for lang in ('en', 'es')}
    system = System(Config(), tokens).eval()
    rows = [dict(world=str(i), template=t, split='synthetic', task='graph', operation='follow',
                 depth=2, fields=[[1, i+6, 8, 22, i+6, 22], [1, 8, i+6, 23, i+6, 23]],
                 text={'en': f'e{i}', 'es': f'e{i}'}, answer=f'e{i}')
            for t in (0, 1) for i in (0, 1)]
    return system, rows


def test_interventions_preserve_weights_and_rotate_whole_inputs(monkeypatch):
    torch.set_num_threads(1)
    system, rows = fixture()
    original = controls.unroll
    observed = []

    def track(core, cfg, slots, contexts, *, memory, fixed_depth):
        assert memory is None and fixed_depth == 8 and not torch.is_grad_enabled()
        observed.append(slots)
        return original(core, cfg, slots, contexts, memory=memory, fixed_depth=fixed_depth)

    monkeypatch.setattr(controls, 'unroll', track)
    before = weight_hash(system)
    result = study.measure(system, rows, monotonic() + 60)
    assert before == result['weights'] == weight_hash(system)
    assert len(observed) == 16
    for start in (0, 8):
        for j in (0, 3, 6):
            x, shuffled = observed[start+j:start+j+2]
            assert torch.equal(x.values.roll(-1, 0), shuffled.values)
            assert torch.equal(x.valid.roll(-1, 0), shuffled.valid)
    for item in result['predictions']:
        assert item['world'] != item['donor'] and len(item['paths']) == 12
        assert item['paths']['en_mask']['mask_errors'] == 0
    with pytest.raises(TimeoutError):
        study.measure(system, rows, monotonic() - 1)
    with pytest.raises(ValueError, match='partners'):
        controls.evaluate_batch(system, [rows[0], rows[0]])


def test_reference_mask_restores_false_negatives():
    system, _ = fixture()
    encoder = system.encoder_en
    with torch.no_grad():
        encoder.validity_head.weight.zero_()
        encoder.validity_head.bias.fill_(-1)
        original = encoder.encode(['e0'])
        assert original.valid.sum() == 1
        mask = torch.zeros_like(original.valid)
        mask[:, :2] = True
        repaired = controls.reference_mask(encoder, ['e0'], mask)
        assert not original.values[:, 1].any() and repaired.values[:, 1].any()
        assert not repaired.values[:, 2:].any()


def test_summaries_pair_by_world_not_language_template_or_seed():
    _, rows = fixture()
    runs = []
    for seed in range(3):
        predictions = []
        for row in rows:
            paths = {p: dict(en=row['answer'], es=None, mask_errors=0) for p in controls.PATHS}
            paths['en']['en'] = None if row['template'] else row['answer'].upper()
            paths['en']['mask_errors'] = 2
            predictions.append(dict(world=row['world'], template=row['template'],
                                    donor=str(1-int(row['world'])), paths=paths))
        runs.append(dict(seed=seed, predictions=predictions))
    report = stats.summarize(rows, runs)
    task = report['tasks']['graph']
    assert task['primary']['value'] == -.5 and task['primary']['clusters'] == 2
    assert task['interaction']['value'] == -1
    cell = next(c for c in report['cells'] if c['path'] == c['output'] == 'en' and not c['template'])
    assert cell['semantic'] == 1 and cell['raw'] == 0 and cell['mask_error'] == 2/32
    assert all(c['decode_failure'] == 1 for c in report['cells'] if c['output'] == 'es')
    for bad in [rows[:-1], rows + rows[:1], rows[::-1]]:
        with pytest.raises(ValueError):
            stats.summarize(bad, runs)
    invalid = deepcopy(runs)
    invalid[1]['predictions'][0]['donor'] = rows[0]['world']
    with pytest.raises(ValueError, match='donor'):
        stats.summarize(rows, invalid)
    broken = deepcopy(runs)
    del broken[2]['predictions'][0]['paths']['es']
    with pytest.raises(ValueError, match='intervention'):
        stats.summarize(rows, broken)
    with pytest.raises(ValueError, match='seeds'):
        stats.summarize(rows, runs[:2])


def test_missing_checkpoints_block_preflight(tmp_path):
    expected = [dict(seed=i, checkpoint_id=str(i)) for i in range(3)]
    with pytest.raises(ValueError, match='Checkpoint mismatch'):
        preflight.verify_checkpoints([tmp_path]*3, expected)
