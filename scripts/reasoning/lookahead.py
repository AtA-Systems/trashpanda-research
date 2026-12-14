"""10D: forecast action outcomes before executing frozen 10C policies."""
import random
from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F

from scripts.reasoning import planning
from scripts.reasoning.goal_worlds import SIZE

MODES = ('reactive', 'one', 'two', 'exact1', 'exact2', 'retry')
TOOLS = planning.FINISH
SIZES = dict(train=4096, validation=512, test=512)


def specs(seed):
    return [dict(id='predictor', seed=920000+seed, world_seed=seed, steps=2000, lr=.003)]


@lru_cache(maxsize=1)
def transitions():
    values = torch.arange(SIZE)
    x = torch.cartesian_prod(values, values, torch.arange(TOOLS))
    return x, planning.move(x[:, :2], x[:, 2])


def data(spec, split):
    if split not in SIZES:
        raise ValueError(split)
    x, y = transitions()
    order = list(range(len(x)))
    random.Random(930000+spec['world_seed']).shuffle(order)
    start = sum(SIZES[k] for k in list(SIZES)[:list(SIZES).index(split)])
    idx = torch.tensor(order[start:start+SIZES[split]])
    return dict(x=x[idx], y=y[idx])


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('basis', torch.eye(SIZE))
        self.net = nn.Sequential(nn.Linear(2*SIZE+TOOLS, 128), nn.ReLU(), nn.Linear(128, 128),
                                 nn.ReLU(), nn.Linear(128, 2*SIZE))

    def forward(self, x):
        features = torch.cat((self.basis[x[:, :2]].flatten(1), self.basis[x[:, 2], :TOOLS]), 1)
        return self.net(features).reshape(-1, 2, SIZE)


def model(spec):
    return Predictor()


def loss(spec, pred, target):
    return F.cross_entropy(pred.flatten(0, 1), target.flatten())


class Filter:
    """One instance per episode batch; the planner never sees the actual next return."""
    def __init__(self, policy, mode, table=None):
        if mode not in MODES:
            raise ValueError(mode)
        self.policy, self.mode, self.table = policy, mode, table
        self.history = []

    def blocked(self, state, goal):
        if self.mode == 'retry':
            denied = torch.zeros((len(state), TOOLS), dtype=torch.bool, device=state.device)
            actions = torch.arange(TOOLS, device=state.device)
            for previous, action in self.history:
                denied |= (state == previous).all(1, keepdim=True) & (action[:, None] == actions)
            return denied
        first = self.table[state[:, 0], state[:, 1]]
        denied = (first == state[:, None]).all(2)
        if self.mode in ('two', 'exact2'):
            # Roll the unmodified policy forward once, without recursive filtering.
            simulated = first.flatten(0, 1)
            follow = self.policy.decision(simulated, goal.repeat_interleave(TOOLS, dim=0))[0].argmax(1)
            second = self.table[simulated[:, 0], simulated[:, 1], follow.clamp_max(TOOLS-1)]
            returned = (second.view_as(first) == state[:, None]).all(2)
            denied |= returned & (follow.view_as(denied) != planning.FINISH)
        return denied

    def decision(self, state, goal):
        scores, value = self.policy.decision(state, goal)
        if self.mode == 'reactive':
            return scores, value
        denied = self.blocked(state, goal)
        # Never invent or suppress FINISH. If all tools are vetoed, defer to the policy.
        choice = scores.argmax(1)
        candidates = scores[:, :TOOLS].masked_fill(denied, -torch.inf).argmax(1)
        action = torch.where((choice == planning.FINISH) | denied.all(1), choice, candidates)
        if self.mode == 'retry':
            self.history.append((state, action))
        return (action[:, None] == torch.arange(TOOLS+1, device=state.device)).float(), value
