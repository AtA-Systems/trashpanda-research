"""Experiment 10: supervised two-call policy with private, per-case tools."""
import math
import random

import torch
from torch import nn
from torch.nn import functional as F


REFERENCE = 'learned_tools'
SIZES = {'train': 16384, 'validation': 2048, 'test': 4096}
DESIGN = dict(
    groups=['add_lookup', 'lookup_add', 'lookup_lookup', 'add_add'],
    worlds=SIZES, calls=2, vocabulary='two local aliases per semantic token',
    supervision='independent token, expert action trace, answer digit and direct CE',
    diagnostics='diagnostic_* are correctness indicators encoded as matching/nonmatching labels',
)
ADD, LOOKUP = 0, 1
HEADS = (2, 10, 10)


def specs(seed):
    return [dict(id=role, role=role, seed=1000 + 4 * seed + i, world_seed=seed,
                 steps=steps, lr=.003)
            for i, (role, steps) in enumerate((('encoder', 200), ('core', 1200),
                                               ('decoder', 200), ('direct', 1200)))]


def _permutation(rank):
    pool = list(range(10))
    result = []
    while pool:
        rank, index = divmod(rank, len(pool))
        result.append(pool.pop(index))
    return result


def _trace(task, a, b, c, table):
    # Independent scalar programs, not calls to the policy or batched executor.
    if task == 0:
        r = (a + b) % 10
        return (ADD, a, b), r, (LOOKUP, r, -100), table[r]
    if task == 1:
        r = table[b]
        return (LOOKUP, b, -100), r, (ADD, r, c), (r + c) % 10
    if task == 2:
        r = table[c]
        return (LOOKUP, c, -100), r, (LOOKUP, r, -100), table[r]
    r = (b + c) % 10
    return (ADD, b, c), r, (ADD, r, a), (r + a) % 10


def _worlds(seed, split):
    # A single without-replacement draw partitioned before generating instructions.
    ranks = random.Random(seed).sample(range(math.factorial(10)), sum(SIZES.values()))
    offset = 0
    for name, count in SIZES.items():
        if name == split:
            break
        offset += count
    else:
        raise ValueError(split)
    rng = random.Random(f'tools:{seed}:{split}')
    tasks = list(range(4)) * (count // 4)
    rng.shuffle(tasks)
    rows = []
    for task, rank in zip(tasks, ranks[offset:offset + count]):
        table = _permutation(rank)
        digits = [rng.randrange(10) for _ in range(3)]
        instruction = [10 + task, *digits]
        tokens = [token + 14 * rng.randrange(2) for token in instruction]
        first, result, second, answer = _trace(task, *digits, table)
        rows.append((tokens, instruction, table, first, result, second, answer, task))
    keys = ('tokens', 'instruction', 'table', 'first', 'result', 'second', 'y', 'group')
    return {k: torch.tensor(v, dtype=torch.long) for k, v in zip(keys, zip(*rows))}


def test_data(seed):
    return _worlds(seed, 'test')


def data(spec, split):
    if split not in ('train', 'validation'):
        raise ValueError(split)
    w = _worlds(spec['world_seed'], split)
    role = spec['role']
    if role == 'encoder':
        return dict(x=w['tokens'].flatten(), y=w['instruction'].flatten())
    if role == 'decoder':
        return dict(x=w['y'], y=w['y'])
    if role == 'direct':
        return dict(x=w['instruction'], y=w['y'])
    if role != 'core':
        raise ValueError(role)
    # 10 is the no-result-yet sentinel, never a tool return.
    first = torch.full_like(w['result'], 10)
    feedback = torch.cat((first, w['result']))[:, None]
    return dict(x=torch.cat((w['instruction'].repeat(2, 1), feedback), dim=1),
                y=torch.cat((w['first'], w['second'])))


class CategoricalMLP(nn.Module):
    def __init__(self, vocab, fields, width, outputs):
        super().__init__()
        self.register_buffer('basis', torch.eye(vocab))
        self.layers = nn.Sequential(nn.Linear(vocab * fields, width), nn.ReLU(),
                                    nn.Linear(width, width), nn.ReLU(), nn.Linear(width, outputs))

    def forward(self, x):
        return self.layers(self.basis[x].flatten(1))


def model(spec):
    shapes = {'encoder': (28, 1, 48, 14), 'decoder': (10, 1, 32, 10),
              'core': (14, 5, 160, sum(HEADS)), 'direct': (14, 4, 160, 10)}
    return CategoricalMLP(*shapes[spec['role']])


def loss(spec, pred, target):
    if spec['role'] != 'core':
        return F.cross_entropy(pred, target)
    # The unary tool has no second argument. Sum over cases, not valid slots,
    # so even an all-lookup minibatch has a finite objective.
    return sum(F.cross_entropy(p, t, reduction='sum')
               for p, t in zip(pred.split(HEADS, 1), target.unbind(1))) / len(target)


def execute(action, table):
    """Pure row-local dispatcher. Only a predicted call and private table enter."""
    tool, left, right = action.unbind(1)
    lookup = table.gather(1, left[:, None]).squeeze(1)
    return torch.where(tool == ADD, (left + right) % 10, lookup)


def _policy(core, instruction, feedback):
    logits = core(torch.cat((instruction, feedback[:, None]), 1))
    return torch.stack([p.argmax(1) for p in logits.split(HEADS, 1)], 1)


def _oracle(instruction, feedback):
    # Control only: compose calls from semantic tokens and live feedback.
    task, a, b, c = instruction.unbind(1)
    if feedback is None:
        lookup = (task == 11) | (task == 12)
        left = torch.where(task == 10, a, torch.where(task == 12, c, b))
        right = torch.where(task == 10, b, c)
    else:
        lookup = (task == 10) | (task == 12)
        left = feedback
        right = torch.where(task == 11, c, a)
    return torch.stack((lookup.long(), left, right), 1)


def _rollout(models, instruction, table, *, corrupt=0, disabled=False, oracle=False):
    feedback = None
    actions = []
    for stage in (1, 2):
        if oracle:
            action = _oracle(instruction, feedback)
        else:
            state = torch.full_like(instruction[:, 0], 10) if feedback is None else feedback
            action = _policy(models['core'], instruction, state)
        actions.append(action)
        feedback = torch.zeros_like(action[:, 0]) if disabled else execute(action, table)
        if stage == corrupt:
            feedback = (feedback + 1) % 10
    return models['decoder'](feedback).argmax(1), actions


def _correct(action, truth):
    return ((action == truth) | (truth == -100)).all(1)


@torch.no_grad()
def evaluate(seed, models, test):
    tokens, clean, table = test['tokens'], test['instruction'], test['table']
    encoded = models['encoder'](tokens.flatten()).argmax(1).view_as(tokens)
    prediction, actions = _rollout(models, encoded, table)
    out = {REFERENCE: prediction,
           'oracle_instruction': _rollout(models, clean, table)[0],
           'oracle_tools_instruction': _rollout(models, clean, table, oracle=True)[0],
           'corrupt_return_1': _rollout(models, encoded, table, corrupt=1)[0],
           'corrupt_return_2': _rollout(models, encoded, table, corrupt=2)[0],
           'disabled_tools': _rollout(models, encoded, table, disabled=True)[0],
           'direct_no_tools': models['direct'](encoded).argmax(1)}
    # Labels and traces are used only for scoring after all rollouts.
    y = test['y']
    for i, key in enumerate(('first', 'second')):
        ok = _correct(actions[i], test[key])
        out[f'diagnostic_call_{i + 1}_exact'] = torch.where(ok, y, (y + 1) % 10)
    return out
