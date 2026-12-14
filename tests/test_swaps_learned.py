import torch
from scripts.swaps import learned as study


def test_alignment_and_frozen_targets():
    torch.set_num_threads(1)
    specs = study.specs(97)
    models = {s['id']: study.model(s).eval() for s in specs}
    a, b = [study.dictionary(k, models, 'cpu') for k in 'AB']
    assert not a.requires_grad and not torch.equal(a, b)
    torch.testing.assert_close(a.norm(dim=1), torch.ones(8))
    torch.testing.assert_close(a @ study.alignment(a, b), b, atol=1e-5, rtol=1e-5)
    matched = [s for s in specs if s['id'] in ('efixed', 'eA1', 'eB')]
    inputs = [study.prepare(s, study.data(s, 'validation'), models) for s in matched]
    assert all(torch.equal(d['x'], inputs[0]['x']) for d in inputs)
    assert not torch.equal(inputs[0]['y'], inputs[1]['y'])
    for spec in specs:
        batch = study.prepare(spec, study.data(spec, 'validation'), models)
        value = study.loss(spec, models[spec['id']](batch['x']), batch['y'])
        assert torch.isfinite(value)
    test = study.test_data(97)
    with torch.no_grad():
        preds = study.evaluate(97, models, test)
    assert len(preds) == 22 and all(x.shape == (4096,) for x in preds.values())
