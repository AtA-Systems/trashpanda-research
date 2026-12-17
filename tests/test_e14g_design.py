"""14G design tests. Random model only, no training or experimental examples."""
import pytest
from scripts import e14g_design as g


def test_inputs_matching_and_budget():
    p = g.plan()
    by_key = {t['key']: t for t in p['sources']}
    assert len(by_key) == len(p['sources']) == 20
    assert len({t['parent'] for t in by_key.values()}) == 10
    assert p['totals'] == dict(fits=18, updates=18432, presentations=1179648,
                               matched_presentations=393216, audited_cells=304)
    assert len({j['key'] for j in p['jobs']}) == 18
    for case, failed, control, slot in g.CASES:
        assert by_key[failed]['language'] == by_key[control]['language']
        assert by_key[failed]['parent'] != by_key[control]['parent']
        for key in (failed, control):
            jobs = [j for j in p['jobs'] if j['input'] == key]
            assert [j['arm'] for j in jobs] == list(g.ARMS)
            assert len({j['deck'] for j in jobs}) == 1
            assert all(j['forced_slot'] == (slot if key == control else None) for j in jobs)
    assert len({j['deck'] for j in p['jobs']}) == 6


def test_fail_closed_screen():
    peaks = [0.]*32
    assert g.screen(.00099, 0, peaks) == ('keep', None)
    assert g.screen(.001, 0, peaks) == ('reject', None)
    peaks[17] = .005
    assert g.screen(.0009, 0, peaks) == ('repair', 17)
    assert g.screen(.0009, 1, peaks) == ('reject', None)
    peaks[1] = .005
    assert g.screen(.002, 0, peaks) == ('reject', None)
    with pytest.raises(ValueError): g.screen(float('nan'), 0, peaks)
    with pytest.raises(ValueError): g.screen(.001, 0, peaks[:-1])


def test_causal_decision_and_no_pooling():
    edge = dict(broken=10, repaired=9, donor_repaired=8, reproduced=8,
                mask_repaired=1, neighbor_repaired=1, new_errors=4)
    assert g.localized(**edge) == 'localized'
    assert g.localized(**dict(edge, broken=9)) == 'low-signal'
    for k in ('repaired','donor_repaired','reproduced'):
        assert g.localized(**(edge | {k:edge[k]-1})) == 'not-localized'
    for k in ('mask_repaired','neighbor_repaired','new_errors'):
        assert g.localized(**(edge | {k:edge[k]+1})) == 'not-localized'
    assert g.integration([4]*8) and not g.integration([0]*7+[5])
    with pytest.raises(ValueError): g.integration([0]*7)
    flags = {arm:[True]*6 for arm in g.ARMS}
    assert g.nominate(flags) == 'continue-row'
    flags['continue-row'][1] = False
    assert g.nominate(flags) == 'reset-row'
    flags['reset-row'][4] = False
    assert g.nominate(flags) is None
    flags['continue-all'].pop()
    with pytest.raises(ValueError): g.nominate(flags)


def test_isolated_query_change_on_random_model():
    import torch
    from scripts import e14_mod
    from torch.nn.attention import SDPBackend, sdpa_kernel
    encoder = e14_mod.build('S', 803, 'cpu', batch_size=64).encoder_en.eval()
    assert tuple(encoder.queries.shape) == (32, 256)
    tokens = torch.tensor([[1, 4, 5, 6, 2, 0], [1, 8, 9, 7, 4, 2]])
    with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
        for i in (1, 17):
            before, logits = encoder(tokens)
            encoder.queries[i].neg_()
            after, other = encoder(tokens)
            keep = torch.arange(32) != i
            assert torch.equal(before.values[:,keep], after.values[:,keep])
            assert torch.equal(logits[:,keep], other[:,keep])
            assert not torch.equal(before.values[:,i], after.values[:,i])
