"""10B: a shared, supervised controller. Only the dispatcher sees private tables."""
from functools import lru_cache

import torch
from torch.nn import functional as F

from scripts.reasoning import branch_worlds, tools

ADD, LOOKUP, THINK, FINISH = range(4)
HEADS = (4, 10, 10, 10)
LIMIT = 12
REFERENCE = 'adaptive'
CONDITIONS = (REFERENCE, 'fixed_two', 'direct', 'oracle', 'corrupt_first')
DESIGN = dict(sizes=branch_worlds.SIZES, train_calls=[0, 4], test_calls=[0, 8],
              decision_limit=LIMIT, held_out='LLL ignoring THINK', actions=['ADD', 'LOOKUP', 'THINK', 'FINISH'],
              conditions=list(CONDITIONS), timeout=-1, supervision='expert local decisions, no depth input')
worlds = lru_cache(maxsize=3)(branch_worlds.worlds)


def specs(seed):
    return [dict(id=name, seed=810000 + 10*seed + i, world_seed=seed, steps=steps, lr=.003)
            for i, (name, steps) in enumerate([('encoder', 200), ('decoder', 200),
                                                 ('core', 2000), ('direct', 2000)])]


def test_data(seed):
    return worlds(seed, 'test')


def local(instruction, rows, state):
    fields = instruction[:, 1:].reshape(-1, 10, 4)[rows, state]
    return torch.cat((state[:, None], fields), 1)


def data(spec, split):
    if split not in ('train', 'validation'):
        raise ValueError(split)
    w = worlds(spec['world_seed'], split)
    role = spec['id']
    if role == 'encoder':
        return dict(x=w['tokens'].flatten(), y=w['instruction'].flatten())
    if role == 'decoder':
        return dict(x=w['y'], y=w['y'])
    if role == 'direct':
        return dict(x=w['instruction'], y=w['y'])
    rows, times = (w['expert'][:, :, 0] >= 0).nonzero(as_tuple=True)
    trace = w['expert'][rows, times]
    state = trace[:, 1]
    internal = torch.where(trace[:, 0] == THINK, 9-state, -100)
    return dict(x=local(w['instruction'], rows, state), y=torch.cat((trace, internal[:, None]), 1))


def model(spec):
    shapes = {'encoder': (20, 1, 48, 10), 'decoder': (10, 1, 32, 10),
              'core': (10, 5, 128, sum(HEADS)), 'direct': (10, 41, 128, 10)}
    return tools.CategoricalMLP(*shapes[spec['id']])


def loss(spec, pred, target):
    if spec['id'] != 'core':
        return F.cross_entropy(pred, target)
    return sum(F.cross_entropy(p, t, reduction='sum') for p, t in
               zip(pred.split(HEADS, 1), target.unbind(1))) / len(target)


def rollout(models, instruction, table, condition):
    """No labels, traces, depth or oracle state enter the learned loop."""
    state = instruction[:, 0].clone()
    calls = torch.zeros_like(state)
    answer = torch.full_like(state, -1)
    log = state.new_full((len(state), LIMIT, 4), -1)
    active = torch.arange(len(state), device=state.device)
    for step in range(LIMIT):
        if not len(active):
            break
        x = local(instruction, active, state[active])
        if condition == 'oracle':
            left, a, b, op, right = x.unbind(1)
            act = torch.where(a == b, FINISH, op)
            internal = 9-left
        else:
            scores, p, q, h = models['core'](x).split(HEADS, 1)
            left, right, internal = p.argmax(1), q.argmax(1), h.argmax(1)
            act = scores.argmax(1)
            if condition == 'fixed_two':
                act = torch.where(calls[active] == 2, FINISH, scores[:, :FINISH].argmax(1))
        external = act < THINK
        ids = active[external]
        nxt = torch.where(act == THINK, internal, left)
        if len(ids):
            action = torch.stack((act, left, right), 1)[external]
            value = tools.execute(action, table[ids])
            if condition == 'corrupt_first':
                value = (value + (calls[ids] == 0).long()) % 10
            nxt[external] = value
            calls[ids] += 1
        log[active, step] = torch.stack((act, left, torch.where(act == ADD, right, -100), nxt), 1)
        state[active] = nxt
        done = act == FINISH
        if done.any():
            answer[active[done]] = models['decoder'](nxt[done]).argmax(1)
        active = active[~done]
    return answer, log


@torch.no_grad()
def evaluate(seed, models, test):
    tokens = test['tokens']
    encoded = models['encoder'](tokens.flatten()).argmax(1).view_as(tokens)
    result = {'direct': models['direct'](encoded).argmax(1)}
    for condition in CONDITIONS:
        if condition != 'direct':
            instruction = test['instruction'] if condition == 'oracle' else encoded
            pred, trace = rollout(models, instruction, test['table'], condition)
            result[condition] = pred
            if condition == REFERENCE:
                result['trace'] = trace
    return result
