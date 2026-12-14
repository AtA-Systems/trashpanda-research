import time

import torch

from scripts.reasoning import lookahead as study, lookahead_run as runner, planning
from scripts.swaps import run as engine


class SwapFirst:
    def decision(self, state, goal):
        scores = torch.tensor([4., 1., 2., 3., 5., 0.]).expand(len(state), -1).clone()
        scores[(state == goal).all(1), 5] = 6
        return scores, None


def test_split_coverage_and_pilot_restart():
    spec, = study.specs(97)
    seen = set()
    for split, count in study.SIZES.items():
        batch = study.data(spec, split)
        items = set(map(tuple, batch['x'].tolist()))
        assert len(items) == count and seen.isdisjoint(items)
        seen.update(items)
        assert torch.equal(batch['y'], planning.move(batch['x'][:, :2], batch['x'][:, 2]))
    assert len(seen) == 32*32*5
    cfg = runner.config(97)
    deadline = time.time()+600
    states = engine.train(study, cfg, 'cpu', deadline, 'initial')
    blob = engine.pack(dict(states=states, plan='test', seed=97))
    assert len(blob) < 10*1024**2
    engine.train(study, cfg, 'cpu', deadline, 'resume', engine.unpack(blob, 'test', 97))


def test_forecasts_and_real_retry_are_distinct():
    state = torch.tensor([[3, 3], [3, 6], [5, 4], [1, 2]])
    goal = torch.tensor([[6, 4], [7, 9], [4, 5], [1, 2]])
    table = study.transitions()[1].view(32, 32, 5, 2)
    expected = {'reactive': [4, 4, 4, 5], 'one': [0, 4, 4, 5], 'two': [0, 0, 4, 5]}
    for mode, actions in expected.items():
        net = study.Filter(SwapFirst(), mode, table)
        assert net.decision(state, goal)[0].argmax(1).tolist() == actions
    net = study.Filter(SwapFirst(), 'retry')
    assert net.decision(state, goal)[0].argmax(1).tolist() == expected['reactive']
    assert net.decision(state, goal)[0].argmax(1).tolist() == [0, 0, 0, 5]
    fake = table.clone()
    fake[3, 3, 4] = torch.tensor([4, 3])
    assert study.Filter(SwapFirst(), 'one', fake).decision(state, goal)[0].argmax(1)[0] == 4


def test_all_vetoed_and_finish_never_forced():
    table = torch.zeros((32, 32, 5, 2), dtype=torch.long)
    x = torch.zeros((2, 2), dtype=torch.long)
    goal = torch.tensor([[0, 1], [0, 0]])
    net = study.Filter(SwapFirst(), 'two', table)
    assert net.decision(x, goal)[0].argmax(1).tolist() == [4, 5]
