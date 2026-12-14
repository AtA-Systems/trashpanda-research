"""Independent route-following studies. Only the core sees a complete graph."""
import random
from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F

from scripts.reasoning import codecs

STUDIES = ('isolation', 'modalities', 'upgrade', 'monolith')
SIZES = {'train': 4096, 'validation': 1024, 'test': 4096}
PRIMARY = {
    'isolation': 'Correct terminal ID after 4-6 hops vs one read and scrambled value bindings.',
    'modalities': 'All nine surface pairs vs symbol/symbol with one frozen core.',
    'upgrade': 'Replace flat core with shared recurrent attention, same data and fixed endpoints.',
    'monolith': 'Separately supervised vs identical jointly fitted graph at equal total optimizer steps.',
}
REFERENCES = dict(isolation='pipeline', modalities='symbol/symbol', upgrade='flat', monolith='modular')


def base(name, seed):
    return 700000 + STUDIES.index(name) * 100000 + 500 * seed


@lru_cache(maxsize=8)
def worlds(root):
    # Fix node 0 first to canonicalize rotations of directed Hamiltonian cycles.
    rng = random.Random(root)
    result, seen = {}, set()
    for split, size in SIZES.items():
        rows = []
        while len(rows) < size:
            cycle = (0, *rng.sample(range(1, 10), 9))
            if cycle in seen:
                continue
            seen.add(cycle)
            start = rng.randrange(10)
            facts = [(cycle[i], cycle[(i + 1) % 10]) for i in rng.sample(range(10), 10)]
            tokens = [x for edge in facts for x in edge] + [cycle[start]]
            answers = [cycle[(start + i) % 10] for i in range(1, 7)]
            rows.append(tokens + answers)
        result[split] = torch.tensor(rows, dtype=torch.long)
    return result


def cases(root, split, depth):
    values = worlds(root)[split]
    hops = torch.arange(len(values)) % depth
    return values[:, :21], hops, values[torch.arange(len(values)), 21 + hops]


def wire(ids):
    return F.one_hot(ids, num_classes=10).float()


def pack(tokens, hops):
    # Structural instruction only: a unary mask of how many reads the question requests.
    mask = (torch.arange(tokens.size(-1), device=hops.device)[None, :] <= hops[:, None])
    return torch.cat([tokens, mask[:, None].float()], dim=1)


def encode(net, x):
    return torch.cat((net(x[:, :21]).softmax(-1), x[:, 21:, :10]), dim=1)


class Reader(nn.Module):
    """Learn the key match; the architecture supplies a repeated attention read."""
    def __init__(self, continuous=False):
        super().__init__()
        self.weights = nn.Parameter(.01 * torch.randn(10, 10))
        self.continuous = continuous

    def forward(self, x, limit=6):
        keys, values = x[:, :20:2], x[:, 1:20:2]
        current = x[:, 20:21]
        for i in range(limit):
            query = current @ self.weights
            if self.continuous:
                query = query + current
            logits = 12 * torch.bmm(query, keys.transpose(1, 2))
            result = torch.bmm(logits.softmax(-1), values)
            current = torch.where(x[:, 21:22, i:i+1].bool(), result, current)
        return current[:, 0]


class Joint(nn.Module):
    """One graph with only final surface supervision, no stage-specific losses."""
    def __init__(self, root, continuous):
        super().__init__()
        self.continuous = continuous
        # Start from the identical parameter tensors as the three isolated modules.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(root + 1)
            self.perception = codecs.encoder('symbol')
            torch.random.default_generator.manual_seed(root + 2)
            self.reasoner = Reader(continuous)
            torch.random.default_generator.manual_seed(root + 3)
            self.output = codecs.decoder('symbol')

    def forward(self, x):
        if self.continuous:
            latent = F.normalize(self.perception(x[:, :21]), dim=-1)
            tokens = torch.cat((latent, x[:, 21:, :10]), dim=1)
        else:
            tokens = encode(self.perception, x)
        return self.output(self.reasoner(tokens))


class Routes:
    def __init__(self, name):
        self.name = name
        self.modes = codecs.MODES if name == 'modalities' else ('symbol',)
        self.REFERENCE = REFERENCES[name]
        self.DESIGN = dict(primary=PRIMARY[name], groups=[f'hop-{i}' for i in range(1, 7)],
                           worlds='unique shuffled ten-node directed cycles per split per seed',
                           sizes=SIZES, training_hops=[1, 2, 3], surfaces=codecs.DESIGN,
                           input='21 local IDs (ten edges, start) plus structural unary hop count',
                           core='six masked reads; learned 10x10 key match; attention scale 12',
                           output='one ten-dimensional vector only')

    def specs(self, seed):
        root = base(self.name, seed)

        def spec(key, role, offset, steps, mode='symbol'):
            return dict(id=key, root=root, role=role, seed=root + offset, steps=steps,
                        mode=mode, lr=.003)

        specs = [spec('reader', 'reader', 2, 800)]
        for i, mode in enumerate(self.modes):
            specs.extend([spec('in-' + mode, 'in', 1 + 10*i, 400, mode),
                          spec('out-' + mode, 'out', 3 + 10*i, 400, mode)])
        if self.name == 'upgrade':
            specs.extend([spec('flat', 'flat', 2, 800), spec('long', 'long', 2, 800)])
        if self.name == 'monolith':
            specs.extend([spec('joint', 'joint', 2, 1600), spec('continuous', 'continuous', 2, 1600)])
        return specs

    def data(self, spec, split):
        role, mode, root = spec['role'], spec['mode'], spec['root']
        offset = 100 if split == 'train' else 200
        if role in ('in', 'out'):
            rng = random.Random(spec['seed'] + offset)
            ids = torch.tensor([rng.randrange(10) for _ in range(SIZES[split])])
            if role == 'in':
                return dict(x=codecs.observations(ids, mode, spec['seed'] + offset + 40), y=ids)
            return dict(x=wire(ids), y=codecs.output_ids(ids, mode))
        ids, hops, y = cases(root, split, 6 if role == 'long' else 3)
        if role in ('joint', 'continuous'):
            x = codecs.observations(ids, mode, root + offset + 50)
            return dict(x=pack(x, hops), y=codecs.output_ids(y, mode))
        return dict(x=pack(wire(ids), hops), y=y)

    def model(self, spec):
        role = spec['role']
        if role == 'in':
            return codecs.encoder(spec['mode'])
        if role == 'out':
            return codecs.decoder(spec['mode'])
        if role == 'flat':
            return nn.Sequential(nn.Flatten(), nn.Linear(220, 96), nn.ReLU(),
                                 nn.Linear(96, 96), nn.ReLU(), nn.Linear(96, 10))
        if role in ('joint', 'continuous'):
            return Joint(spec['root'], role == 'continuous')
        return Reader()

    def loss(self, spec, prediction, target):
        if spec['role'] in ('reader', 'long'):
            return F.nll_loss(prediction.clamp_min(1e-10).log(), target)
        return F.cross_entropy(prediction, target)

    def test_data(self, seed):
        root = base(self.name, seed)
        ids, hops, y = cases(root, 'test', 6)
        return dict(y=y, group=hops, canonical=pack(wire(ids), hops),
                    **{m: pack(codecs.observations(ids, m, root + 350), hops) for m in self.modes})

    def evaluate(self, seed, models, test):
        def decode(vector, mode='symbol'):
            return codecs.semantic_ids(models['out-' + mode](vector).argmax(-1), mode)

        reader = models['reader']
        x = encode(models['in-symbol'], test['symbol'])
        answer = reader(x)
        out = {self.REFERENCE: decode(answer)}
        if self.name == 'isolation':
            broken = x.clone()
            broken[:, 1:20:2] = x[:, 1:20:2].roll(1, dims=1)
            permuted = x.clone()
            permuted[:, :20] = x[:, :20].roll(2, dims=1)
            blank = x.clone()
            blank[:, :20] = .1
            out.update(one_read=decode(reader(x, limit=1)), broken_bindings=decode(reader(broken)),
                       query_only=decode(reader(blank)), shuffled_answer=decode(answer.roll(1, 0)),
                       reordered_facts=decode(reader(permuted)),
                       ideal_interface=reader(test['canonical']).argmax(-1),
                       no_core=decode(x[:, 20]), zero_answer=decode(torch.zeros_like(answer)))
            # Equality attention with no learning quantifies how much the architecture supplies.
            fixed = Reader().to(x.device)
            fixed.weights.copy_(torch.eye(10, device=x.device))
            out['fixed_equality'] = decode(fixed(x))
        elif self.name == 'modalities':
            for source in self.modes:
                latent = encode(models['in-' + source], test[source])
                message = reader(latent)
                for target in self.modes:
                    out[source + '/' + target] = decode(message, target)
                out['misaligned/' + source] = decode(message.roll(1, -1))
        elif self.name == 'upgrade':
            out = dict(flat=decode(models['flat'](x).softmax(-1)), recurrent=decode(answer),
                       recurrent_long=decode(models['long'](x)), capped_three=decode(reader(x, limit=3)),
                       flat_clean=models['flat'](test['canonical']).argmax(-1))
        else:
            for key in ('joint', 'continuous'):
                pred = models[key](test['symbol']).argmax(-1)
                out[key] = codecs.semantic_ids(pred, 'symbol')
        return out
