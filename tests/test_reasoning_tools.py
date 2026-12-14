"""CPU mechanics only: no optimizer steps or fitted components."""
import torch
from torch import nn
from torch.nn import functional as F

from scripts.reasoning import tools


def test_distinct_balanced_worlds_and_replay():
    seen = set()
    for split, n in tools.SIZES.items():
        w = tools._worlds(97, split)
        assert w['group'].bincount().tolist() == [n // 4] * 4
        assert torch.equal(w['tokens'] % 14, w['instruction'])
        assert all(sorted(row) == list(range(10)) for row in w['table'].tolist())
        seen.update(map(tuple, w['table'].tolist()))
    assert len(seen) == sum(tools.SIZES.values())
    assert len(w['y']) == 4096
    for key, tensor in tools.test_data(97).items():
        assert tensor.dtype == torch.long and torch.equal(tensor, w[key])


def test_component_contract_and_trace_inputs():
    total = 0
    for spec in tools.specs(97):
        assert spec['steps'] > 0 and spec['steps'] % 100 == 0
        net = tools.model(spec)
        total += sum(p.numel() for p in net.parameters())
        batch = tools.data(spec, 'validation')
        assert set(batch) == {'x', 'y'}
        x, y = batch['x'], batch['y']
        if spec['role'] == 'core':
            w = tools._worlds(97, 'validation')
            first, second = x.chunk(2)
            assert first.shape[1] == 5 and (first[:, 4] == 10).all()
            assert torch.equal(first[:, :4], second[:, :4])
            assert torch.equal(second[:, 4], w['result'])
            assert torch.equal(y, torch.cat((w['first'], w['second'])))
            x, y = x[y[:, 0] == tools.LOOKUP], y[y[:, 0] == tools.LOOKUP]
        elif spec['role'] == 'direct':
            assert x.shape[1] == 4
        else:
            assert x.ndim == 1
        objective = tools.loss(spec, net(x[:32]), y[:32])
        assert objective.ndim == 0 and torch.isfinite(objective)
    assert total < 150000


def test_executor_and_oracle_match_independent_traces():
    w = tools.test_data(1)
    feedback = None
    for call, result in [('first', 'result'), ('second', 'y')]:
        action = tools._oracle(w['instruction'], feedback)
        assert tools._correct(action, w[call]).all()
        feedback = tools.execute(action, w['table'])
        assert torch.equal(feedback, w[result])


class LocalEncoder(nn.Module):
    def forward(self, x):
        assert x.ndim == 1
        return F.one_hot(x % 14, 14).float()


class DigitDecoder(nn.Module):
    def forward(self, x):
        assert x.ndim == 1
        return F.one_hot(x, 10).float()


class RecordingCore(nn.Module):
    def __init__(self):
        super().__init__()
        self.inputs = []

    def forward(self, x):
        assert x.shape[1] == 5
        self.inputs.append(x.clone())
        feedback = None if (x[:, 4] == 10).all() else x[:, 4]
        action = tools._oracle(x[:, :4], feedback)
        return torch.cat([F.one_hot(v, n) for v, n in zip(action.unbind(1), tools.HEADS)], 1).float()


def test_live_feedback_and_controls_without_teacher_forcing():
    w = {k: v[:64] for k, v in tools.test_data(2).items()}
    core = RecordingCore()
    models = dict(encoder=LocalEncoder(), core=core, decoder=DigitDecoder(),
                  direct=tools.model(tools.specs(2)[-1]))
    out = tools.evaluate(2, models, w)
    assert all(v.shape == (64,) and v.dtype == torch.long for v in out.values())
    for name in (tools.REFERENCE, 'oracle_instruction', 'oracle_tools_instruction',
                 'diagnostic_call_1_exact', 'diagnostic_call_2_exact'):
        assert torch.equal(out[name], w['y'])
    assert (out['corrupt_return_1'] != w['y']).all()
    assert torch.equal(out['corrupt_return_2'], (w['y'] + 1) % 10)
    assert (out['disabled_tools'] == 0).all()
    assert torch.equal(core.inputs[1][:, 4], w['result'])
    # Override both calls with lookup(0), even on pure arithmetic instructions.
    forced = torch.zeros(64, sum(tools.HEADS))
    forced[:, tools.LOOKUP] = 1
    wrong, _ = tools._rollout(dict(models, core=lambda _: forced), w['instruction'], w['table'])
    assert torch.equal(wrong, w['table'][:, 0])
    assert any(torch.equal(x[:, 4], (w['result'] + 1) % 10) for x in core.inputs)
    altered = dict(w, result=(w['result'] + 1) % 10, first=w['first'].clone(),
                   second=w['second'].clone(), y=(w['y'] + 3) % 10)
    for key in ('first', 'second'):
        altered[key][:, 1] = (altered[key][:, 1] + 1) % 10
    other = tools.evaluate(2, models, altered)
    for name, values in other.items():
        if name.startswith('diagnostic_'):
            assert torch.equal(values, (altered['y'] + 1) % 10)
        else:
            assert torch.equal(values, out[name])
