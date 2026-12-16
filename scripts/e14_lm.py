"""14A synthetic M/M+ graphs. Only `model.lm` is deployed in either arm."""
import torch
from torch import nn
from torch.nn import functional as F

from scripts import d13_data as corpus
from scripts.e14_sizes import check_size
from trashpanda.cognition import tasks
from trashpanda.cognition.training import pad_fields
from trashpanda.config import ModelConfig
from trashpanda.model import build_model

BATCH, CONTEXT, GENERATION = 16, 48, 8
ROWS, STEPS, WIDTH = 32, 8, 288
LANGS = ('en', 'es')
SPECIAL = ('<pad>', '<bos>', '<eos>', '<unk>')
WORDS = set().union(*(corpus.tokenizer(lang).ids for lang in LANGS))
VOCAB = (*SPECIAL, *sorted(WORDS.difference(SPECIAL)),
         '<src_en>', '<src_es>', '<dst_en>', '<dst_es>', '<answer>')
IDS = {word: i for i, word in enumerate(VOCAB)}
SYMBOLS = corpus.SYMBOLS
IGNORE = -100


def prompt(task, src, dst):
    """Solver-free inference prefix, including the marker."""
    if src not in LANGS or dst not in LANGS:
        raise ValueError('Unsupported direction')
    words = tasks.render(task, src, 0).split()
    if len(words) + 4 + GENERATION > CONTEXT or not set(words) <= WORDS.difference(SPECIAL):
        raise ValueError('Prompt exceeds generation context or grammar vocabulary')
    return [IDS[w] for w in ('<bos>', f'<src_{src}>', f'<dst_{dst}>', *words, '<answer>')]


def encode(batch, answers, src, dst, device, *, batch_size=BATCH):
    """Right padding is causally invisible to all scored positions. Labels are shifted."""
    check_size(batch_size)
    if len(batch) != batch_size or len(answers) != batch_size:
        raise ValueError(f'Expected {batch_size} examples')
    inputs, labels, markers = [], [], []
    for task, symbol in zip(batch, answers):
        prefix = prompt(task, src, dst)
        target = [IDS[w] for w in corpus.answer(symbol, dst).split()] + [IDS['<eos>']]
        if len(target) > GENERATION:
            raise ValueError('Answer exceeds generation budget')
        marker = len(prefix) - 1
        sequence = prefix + target
        inputs.append(sequence + [IDS['<pad>']] * (CONTEXT - len(sequence)))
        labels.append([IGNORE] * marker + target + [IGNORE] * (CONTEXT - marker - len(target)))
        markers.append(marker)
    return tuple(torch.tensor(x, device=device) for x in (inputs, labels, markers))


class Monolith(nn.Module):
    def __init__(self, arm, seed, device, batch_size=BATCH):
        super().__init__()
        check_size(batch_size)
        self.batch_size = batch_size
        if arm not in ('M', 'M+'):
            raise ValueError('Unknown LM arm')
        self.arm = arm
        config = ModelConfig(len(VOCAB), 6, WIDTH, 832, CONTEXT, 4)
        self.lm = build_model(config, seed=seed, device=device)
        if arm == 'M+':
            self.heads = nn.ModuleDict({
                'fields': nn.Linear(WIDTH, ROWS * 6 * tasks.FEATURES),
                'valid': nn.Linear(WIDTH, ROWS),
                'states': nn.Linear(WIDTH, STEPS * len(SYMBOLS)),
                'answer': nn.Linear(WIDTH, len(SYMBOLS)),
            }).to(device)

    def forward(self, inputs, markers):
        auxiliary = self.arm == 'M+'
        out = self.lm(input_ids=inputs, output_hidden_states=auxiliary, use_cache=False)
        if not auxiliary:
            return out.logits, {}
        rows = torch.arange(inputs.size(0), device=inputs.device)
        prefix = out.hidden_states[-1][rows, markers]
        return out.logits, {name: head(prefix) for name, head in self.heads.items()}


def build(arm, seed, device, batch_size=BATCH):
    return Monolith(arm, seed, device, batch_size)


def auxiliary_loss(pred, batch, solutions):
    device = pred['answer'].device
    # Ordinary ordered rows, not duplicated query banks. Zero denotes absent fields.
    fields = pad_fields([tasks.structured_rows(t, ROWS) for t in batch], ROWS).to(device)
    valid = fields[:, :, 0].ne(0)
    states, answers = [], []
    for answer, trace in solutions:
        if not 0 < len(trace) <= STEPS:
            raise ValueError('Invalid execution depth')
        states.append([SYMBOLS.index(s) for s in trace] + [IGNORE] * (STEPS - len(trace)))
        answers.append(SYMBOLS.index(answer))
    return (F.cross_entropy(pred['fields'].reshape(-1, tasks.FEATURES), fields.flatten(), ignore_index=0)
            + F.binary_cross_entropy_with_logits(pred['valid'], valid.float())
            + F.cross_entropy(pred['states'].reshape(-1, len(SYMBOLS)), torch.tensor(states, device=device).flatten())
            + F.cross_entropy(pred['answer'], torch.tensor(answers, device=device)))


def loss(model, arm, batch, src, dst):
    if arm != model.arm:
        raise ValueError('LM arm mismatch')
    solutions = [tasks.execute(t) for t in batch]
    inputs, labels, markers = encode(batch, [s[0] for s in solutions], src, dst,
                                     next(model.parameters()).device, batch_size=model.batch_size)
    logits, pred = model(inputs, markers)
    ce = F.cross_entropy(logits.flatten(0, 1), labels.flatten())
    return ce if arm == 'M' else ce + auxiliary_loss(pred, batch, solutions)
