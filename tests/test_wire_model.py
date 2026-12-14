import random
import torch
from scripts import wire_model as wm, role_data
from trashpanda.cognition.training import System, objective, weight_hash
from scripts.query_core import row


def test_symmetric_path_matches_original_core_objective_and_gradients():
    torch.set_num_threads(1)
    words = ['<pad>', '<bos>', '<eos>', '<unk>', 'v0', 'e0']
    system = System(wm.CFG,{'en':words,'es':words}).requires_grad_(False)
    model = wm.Reader(97,256,256)
    system.core, system.core_heads = model.core, model.head
    rng = random.Random(41)
    batch = wm.flatten([role_data.sample(rng,g,False) for g in ('early','variables')])
    expected = objective(system,'core',[row(t,i) for i,t in enumerate(batch)],8)[0].mean()
    expected.backward()
    grads = {k:p.grad.detach().clone() for k,p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    loss = model.loss(system.anchor,system.anchor,batch)
    torch.testing.assert_close(loss,expected,atol=1e-5,rtol=1e-5)
    loss.backward()
    for k,p in model.named_parameters():
        if k.startswith('core.memory'):
            assert p.grad is None and not grads[k].any()
        elif k in grads:
            torch.testing.assert_close(p.grad,grads[k],atol=2e-5,rtol=1e-4)


def test_body_matched_and_adapters_native():
    torch.set_num_threads(1)
    baseline = wm.Reader(97,256,256)
    for i in wm.WIDTHS:
        for o in wm.WIDTHS:
            model = wm.Reader(97,i,o)
            assert weight_hash(model.core.block) == weight_hash(baseline.core.block)
            assert model.core.input_adapter.in_features == i
            assert model.core.answer_adapter.out_features == o
            assert model.head.in_features == 512
