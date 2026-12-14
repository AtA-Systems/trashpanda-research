import json

import pytest
import torch
from torch import nn

from scripts.reasoning import codecs

pytestmark = pytest.mark.unit


def test_design_and_surface_orders():
    assert json.loads(json.dumps(codecs.DESIGN)) == codecs.DESIGN
    assert codecs.MODES == ("symbol", "text", "image")
    ids = torch.arange(10)
    orders = [tuple(codecs.output_ids(ids, mode).tolist()) for mode in codecs.MODES]
    assert len(set(orders)) == 3
    assert all(sorted(order) == list(range(10)) for order in orders)


@pytest.mark.parametrize("mode", codecs.MODES)
def test_surface_round_trip_and_rendered_bits(mode):
    ids = torch.arange(10).reshape(2, 5).T
    indices = codecs.output_ids(ids, mode)
    assert indices.device == ids.device and indices.dtype == torch.long
    assert torch.equal(codecs.semantic_ids(indices, mode), ids)
    forms = [codecs.render(i, mode) for i in indices.flatten().tolist()]
    assert len(set(forms)) == 10
    x = codecs.observations(ids, mode, 17)
    assert x.shape == (*ids.shape, 32) and x.dtype == torch.float32
    assert x.device.type == "cpu"
    for form, row in zip(forms, x.reshape(-1, 32), strict=True):
        bits = "".join(str(int(bit)) for bit in (row > 0).tolist())
        if mode == "image":
            pixels = bits.translate(str.maketrans("01", ".#"))
            assert form == "\n".join(pixels[i:i + 4] for i in range(0, 32, 4))
        elif mode == "text":
            assert form == int(bits, 2).to_bytes(4, "big").decode("ascii")
            assert form.isalpha()
        else:
            assert form == f"{int(bits, 2):08X}"


@pytest.mark.parametrize("mode", codecs.MODES)
def test_local_reproducible_dyadic_noise(mode):
    ids = torch.tensor([[1, 1], [2, 3]])
    state = torch.get_rng_state()
    x = codecs.observations(ids, mode, 11)
    assert torch.equal(state, torch.get_rng_state())
    assert torch.equal(x.flatten(0, 1), codecs.observations(ids.flatten(), mode, 11))
    assert not torch.equal(x[0, 0], x[0, 1])
    assert not torch.equal(x, codecs.observations(ids, mode, 12))
    noise = (x - x.sign()) * 1024
    assert noise.abs().max() <= 255 and (noise.remainder(2) == 1).all()
    ids[0, 0] = 9
    changed = codecs.observations(ids, mode, 11)
    assert torch.equal(x.reshape(-1, 32)[1:], changed.reshape(-1, 32)[1:])
    assert torch.equal(changed[0, 0], codecs.observations(ids[0, 0], mode, 11))
    assert codecs.observations(ids[:0], mode, 11).shape == (0, 2, 32)


@pytest.mark.parametrize("mode", codecs.MODES)
def test_categorical_heads(mode):
    ids = torch.arange(6).reshape(1, 2, 3)
    enc, dec = codecs.encoder(mode), codecs.decoder(mode)
    for head in (enc, dec):
        assert [type(layer) for layer in head] == [nn.Linear, nn.ReLU, nn.Linear]
        assert head[0].out_features == head[2].in_features == 64
    logits = enc(codecs.observations(ids, mode, 0))
    selected = dec(logits.softmax(-1))
    assert logits.shape == selected.shape == (*ids.shape, 10)
    loss = nn.functional.cross_entropy(selected.flatten(0, 2), codecs.output_ids(ids, mode).flatten())
    loss.backward()
    for head in (enc, dec):
        assert all(p.grad is not None and p.grad.isfinite().all() for p in head.parameters())
