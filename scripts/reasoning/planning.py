"""10C: goal-conditioned tool policies. No action hints at inference."""
import torch
from torch import nn
from torch.nn import functional as F

from scripts.reasoning.goal_worlds import LIMIT, SIZE, SIZES, worlds

ARMS = ('imitation', 'rl', 'hybrid')
STEPS = 3000
SWITCH = 1000
SWAP, FINISH = 4, 5
COST, FAILURE, ENTROPY = .03, -.4, .025
DESIGN = dict(arms=list(ARMS), sizes=SIZES, grid=SIZE, limit=LIMIT, train_depth=[0, 4], test_depth=[0, 8],
              tools=['x+1', 'x-1', 'y+1', 'y-1', 'swap', 'finish'], hybrid_switch=SWITCH,
              rewards=dict(success=1, failure=FAILURE, call=-COST), entropy=ENTROPY,
              shock='shift first returned x +1, or -1 at upper edge', controls=['oracle', 'greedy'])


def specs(seed):
    return [dict(id=arm, seed=910000+seed, world_seed=seed, steps=STEPS, lr=.001) for arm in ARMS]


def data(spec, split):
    if split not in ('train', 'validation'):
        raise ValueError(split)
    w = worlds(spec['world_seed'], split)
    # Never supply expert actions to reward-only learning, even for validation.
    labels = w['y'] if spec['id'] != 'rl' and split == 'train' else torch.full_like(w['y'], -1)
    return dict(x=w['x'], y=labels)


def move(state, action, shock=False):
    """Tool executor sees no goal. FINISH preserves the live state."""
    x, y = state.unbind(1)
    u = torch.where(action == SWAP, y, x + (action == 0).long() - (action == 1).long())
    v = torch.where(action == SWAP, x, y + (action == 2).long() - (action == 3).long())
    u, v = u.clamp(0, SIZE-1), v.clamp(0, SIZE-1)
    if shock:
        u = torch.where(action == FINISH, u, torch.where(u == SIZE-1, u-1, u+1))
    return torch.stack((u, v), 1)


def control(state, goal, swap):
    d = goal - state
    dx, dy = d.unbind(1)
    action = torch.where(dx != 0, (dx < 0).long(), torch.where(dy != 0, 2+(dy < 0).long(), FINISH))
    if swap:
        better = 1 + (goal - state.flip(1)).abs().sum(1) < d.abs().sum(1)
        action = torch.where(better, SWAP, action)
    return action


def encode(state, goal):
    # Same fixed comparison features in all arms. No path length or action labels.
    d = torch.cat((goal-state, goal-state.flip(1)), 1).float()
    return torch.cat((state.float()/32, goal.float()/32, d/8, d.sign()), 1)


class Policy(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.arm = spec['id']
        self.seed = spec['seed']
        self.register_buffer('updates', torch.zeros((), dtype=torch.long))
        self.body = nn.Sequential(nn.Linear(12, 96), nn.ReLU(), nn.Linear(96, 96), nn.ReLU(), nn.Linear(96, 7))

    def decision(self, state, goal):
        output = self.body(encode(state, goal))
        return output[:, :6], output[:, 6]

    def forward(self, x):
        if not self.training:
            success, calls, _ = rollout(self, x)
            return ((~success).float() + COST*calls.float()).mean()
        step = int(self.updates.item())
        self.updates.add_(1)
        if self.arm == 'imitation' or (self.arm == 'hybrid' and step < SWITCH):
            return self.decision(x[:, :2], x[:, 2:])[0]
        # A fresh counter-based stream makes sampled trajectories restartable.
        generator = torch.Generator(device=x.device).manual_seed(self.seed*1000003 + step)
        return self.actor_critic(x, generator)

    def actor_critic(self, x, generator):
        state, goal = x.split(2, 1)
        active = torch.ones(len(x), dtype=torch.bool, device=x.device)
        uniform = torch.rand((LIMIT, len(x), 6), device=x.device, generator=generator)
        noise = -torch.log(-torch.log(uniform.clamp_min(1e-8)))
        history = []
        for t in range(LIMIT):
            scores, value = self.decision(state, goal)
            action = (scores.detach() + noise[t]).argmax(1)
            logp = scores.log_softmax(1)
            chosen = logp.gather(1, action[:, None]).squeeze(1)
            entropy = -(logp.exp()*logp).sum(1)
            finish = action == FINISH
            terminal = torch.where((state == goal).all(1), 1., FAILURE)
            reward = torch.where(finish, terminal, -COST) * active
            history.append((chosen, value, entropy, reward, active))
            active = active & ~finish
            state = move(state, torch.where(active, action, FINISH))
        # Undiscounted Monte Carlo returns, learned state baseline. A timeout
        # receives the failure penalty in addition to all its tool costs.
        ret = FAILURE * active.float()
        objective = 0.
        for chosen, value, entropy, reward, valid in reversed(history):
            ret = ret + reward
            adv = ret - value
            objective = objective + valid * (-chosen*adv.detach() + .5*adv.square() - ENTROPY*entropy)
        return objective.mean()


def model(spec):
    return Policy(spec)


def loss(spec, pred, target):
    # Scalar objectives are already reduced; only imitation consumes a label.
    return F.cross_entropy(pred, target) if pred.ndim else pred


@torch.no_grad()
def rollout(policy, cases, shock=False, record=False):
    state, goal = cases.split(2, 1)
    active = torch.ones(len(cases), dtype=torch.bool, device=cases.device)
    calls = torch.zeros_like(active, dtype=torch.long)
    events = []
    for t in range(LIMIT):
        if isinstance(policy, str):
            action = control(state, goal, policy == 'oracle')
        else:
            action = policy.decision(state, goal)[0].argmax(1)
        action = torch.where(active, action, FINISH)
        state = move(state, action, shock and t == 0)
        if record:
            events.append(torch.cat((torch.where(active, action, -1)[:, None], state), 1))
        active = active & (action != FINISH)
        calls += active.long()
    success = ~active & (state == goal).all(1)
    traces = None
    if record:
        traces = [[event for event in log if event[0] >= 0] for log in torch.stack(events, 1).tolist()]
    return success, calls, traces
