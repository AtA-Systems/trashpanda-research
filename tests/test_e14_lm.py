"""Offline fixtures only: no manifests, checkpoints or historical pools."""
import random
from itertools import product

import pytest
import torch

from scripts import d13_data, e14_lm as lm, role_data
from trashpanda.cognition import tasks


@pytest.fixture
def batch():
    rng = random.Random(123)
    return [t for group in d13_data.GROUPS for _ in range(2)
            for t in role_data.sample(rng, group, False)]


def test_inventory_and_pairing():
    m, plus = (lm.build(arm, 123, 'cpu') for arm in ('M', 'M+'))
    assert not hasattr(m, 'heads')
    for model in (m, plus):
        assert sum(p.numel() for p in model.lm.parameters()) == 6_328_512
        assert model.lm.get_input_embeddings().weight is model.lm.get_output_embeddings().weight
    assert sum(p.numel() for p in plus.heads.parameters()) == 1_715_504
    for key, tensor in m.lm.state_dict().items():
        assert torch.equal(tensor, plus.lm.state_dict()[key])


@pytest.mark.parametrize('src,dst', list(product(('en', 'es'), repeat=2)))
def test_coverage_and_shifted_masks(batch, src, dst):
    assert len(lm.IDS) == len(lm.VOCAB) == 73
    x, labels, markers = lm.encode(batch, d13_data.SYMBOLS, src, dst, 'cpu')
    assert x.shape == labels.shape == (16, 48)
    assert markers.max().item() + 1 == 34
    assert markers.max().item() + 1 + 8 <= 48
    assert not x.eq(lm.IDS['<unk>']).any()
    for i, pos in enumerate(markers.tolist()):
        words = [lm.VOCAB[j] for j in x[i].tolist()]
        assert words[:pos+1] == ['<bos>', f'<src_{src}>', f'<dst_{dst}>',
                                 *tasks.render(batch[i], src, 0).split(), '<answer>']
        target = d13_data.answer(d13_data.SYMBOLS[i], dst).split() + ['<eos>']
        assert words[pos+1:] == target + ['<pad>'] * (47-pos-len(target))
        assert labels[i].tolist() == ([-100] * pos + [lm.IDS[w] for w in target]
                                      + [-100] * (48-pos-len(target)))


@pytest.mark.parametrize('arm', ['M', 'M+'])
def test_loss_gradients_and_masks(batch, arm):
    model = lm.build(arm, 42, 'cpu')
    outputs = {}

    def capture(module, args, result):
        logits, pred = result
        outputs.update(tokens=logits, **pred)
        for tensor in outputs.values():
            tensor.retain_grad()

    model.register_forward_hook(capture)
    value = lm.loss(model, arm, batch, 'es', 'en')
    assert value.ndim == 0 and torch.isfinite(value)
    value.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.any(), name
    solutions = [tasks.execute(t) for t in batch]
    _, labels, _ = lm.encode(batch, [s[0] for s in solutions], 'es', 'en', 'cpu')
    assert torch.equal(outputs['tokens'].grad.any(-1), labels.ne(-100))
    if arm == 'M':
        assert set(outputs) == {'tokens'}
        return
    fields = lm.pad_fields([tasks.structured_rows(t, 32) for t in batch], 32)
    assert torch.equal(outputs['fields'].grad.view(16, 32, 6, -1).any(-1), fields.ne(0))
    assert torch.equal(outputs['valid'].grad.lt(0), fields[:, :, 0].ne(0))
    states = outputs['states'].grad.view(16, 8, -1)
    for i, (answer, trace) in enumerate(solutions):
        assert states[i, :len(trace)].argmin(-1).tolist() == [lm.SYMBOLS.index(s) for s in trace]
        assert not states[i, len(trace):].any()
        assert outputs['answer'].grad[i].argmin() == lm.SYMBOLS.index(answer)


@torch.no_grad()
def test_marker_causality_and_example_isolation(batch):
    model = lm.build('M+', 42, 'cpu')
    x, _, markers = lm.encode(batch, lm.SYMBOLS, 'en', 'es', 'cpu')
    logits, pred = model(x, markers)
    changed = x.clone()
    changed[torch.arange(48)[None, :] > markers[:, None]] = lm.IDS['e7']
    other, aux = model(changed, markers)
    assert not torch.equal(logits, other)
    rows = torch.arange(16)
    assert torch.equal(logits[rows, markers], other[rows, markers])
    for key in pred:
        assert torch.equal(pred[key], aux[key])
    x[0].zero_()
    assert torch.equal(logits[1:], model(x, markers)[0][1:])


def test_reject_bad_inputs(batch):
    with pytest.raises(ValueError, match='16 examples'):
        lm.encode(batch[:-1], lm.SYMBOLS, 'en', 'es', 'cpu')
    with pytest.raises(ValueError, match='vocabulary'):
        lm.prompt(dict(batch[0], start='unseen'), 'en', 'es')
    with pytest.raises(ValueError, match='context'):
        lm.prompt(dict(batch[0], edges=batch[0]['edges'] * 5), 'en', 'es')
