"""Synthetic validation only; no historical states or panel inputs."""
import random
import pytest
import torch
from scripts import e14g_diagnostic as d, role_data


def test_same_broken_pairs_only():
    # Broken: 0,1,2. Refits newly correct: 3. Both correct: 4.
    masks = dict(incumbent=23, refit=24, anchor=11, donor=28, reverse=22, neighbor=24, mask=24, opposite=24)
    counts = d.transitions({k:dict(paired=f'{v:024x}') for k,v in masks.items()})
    assert counts == dict(broken=3, fixed=1, repaired=2, donor_repaired=1, reproduced=1,
                          neighbor_repaired=0, mask_repaired=0, new_errors=1)


def test_splice_and_control_bank():
    def slots(v):
        return d.Slots(torch.full((2,32,5), v), torch.full((2,32), bool(v)))
    for i in (1,17):
        states = dict(d.conditions(slots(0), slots(1), slots(2), i))
        for name, row in [('anchor',i),('neighbor',i-1),('opposite',i^16)]:
            assert states[name].values[0,row,0] == 2 and states[name].values.sum() == 20
            assert not states[name].valid.any()
        assert not states['mask'].values.any() and states['mask'].valid.sum() == 2
        assert states['reverse'].values.sum() == 310 and states['reverse'].valid.all()


@pytest.mark.parametrize('group', ['early','late','variables','one'])
def test_synthetic_decode_and_probe(monkeypatch,group):
    monkeypatch.setattr(d,'PAIRS',2)
    rng = random.Random(805)
    rows = [role_data.intervene(rng,role_data.sample(rng,group,False)) for _ in range(2)]
    m = d.e14_mod.build('S', 901, 'cpu', batch_size=64).eval().requires_grad_(False)
    with torch.inference_mode(), d.sdpa_kernel(d.SDPBackend.MATH):
        stats = d.task(m,m.encoder_en,'en',rows,17,group)
    assert len(stats['cells']['es']) == 8
    for dst,cells in stats['cells'].items():
        assert cells['refit'] == cells['incumbent'] == cells['reverse'] == cells['donor']
        assert len(cells['refit']['bits']) == (2 if group == 'one' else 4)
        assert stats['changes'][dst]['broken'] == 0
    if group in ('early','late'):
        p = stats['local']['refit']['probe']
        assert (p['contrast']['anchor'] == 0) == (group == 'early')
        assert p['18']['mass'] is None and len(p['17']['mass']) == 4
        assert sum(r['n'] for r in p['17']['by_label'].values()) == 4
    else:
        assert 'probe' not in stats['local']['refit']


def test_mask_width_form_and_exhaustion():
    gold = ['e1']*192
    outputs = [(d.d13_data.answer('e1','es'),False)]*192
    outputs[-1] = outputs[-1][0],True
    cell = d.cell(outputs,gold,'es',2)
    assert cell['form'] == 191 and cell['exhausted'] == 1 and int(cell['paired'],16) == 2**95-1
    assert 'all_four' not in cell
    with pytest.raises(ValueError): d.cell(outputs,gold,'es',4)
