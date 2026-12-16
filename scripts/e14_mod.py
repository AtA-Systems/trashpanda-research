"""Offline 14A modular graphs. No corpus generation, fitting or evaluation."""
import torch
from torch import nn
from torch.nn import functional as F

from trashpanda.cognition import tasks
from trashpanda.cognition.config import resolve
from trashpanda.cognition.interfaces import Context, Slots
from trashpanda.cognition.language import TextDecoder, TextEncoder, Tokenizer
from trashpanda.cognition.model import Core
from trashpanda.cognition.objectives import alignment, language_loss, masked_mean
from trashpanda.cognition.runtime import unroll
from trashpanda.cognition.training import pad_fields
from scripts import d13_data, role_core
from scripts.e14_sizes import check_size

LANGS = ('en', 'es')
INPUT_LENGTH = 32  # BOS + seven query words + six triples and five separators + EOS
DEPTH = 8


def _reference_vocab():
    # Original symbolic English decoder, not the fresh 13D phrase decoder.
    words = set('graph from follow edges ; variables find after set copy recall key observe value'.split())
    words.update(tasks.ANSWERS + tasks.LABELS)
    return Tokenizer(['<pad>', '<bos>', '<eos>', '<unk>', *sorted(words)])


class _AllValid(nn.Module):
    """Parameterless placeholder for TextEncoder's second return value."""
    def forward(self, values):
        return values.new_ones((*values.shape[:2], 1))


def build(arm, seed, device, batch_size=16):
    check_size(batch_size)
    device = torch.device(device)
    if arm not in ('prefix', 'S', 'J', 'J0') or device.type not in ('cpu', 'cuda'):
        raise ValueError('Expected a CPU or CUDA modular arm')
    cfg = resolve('latent-core-research', dict(seed=seed, device=device.type, batch=batch_size))
    model = nn.Module()
    model.arm, model.config = arm, cfg
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        # Same draws even when J0 discards the Anchor and validity heads.
        anchor = role_core.BankedAnchor(cfg, 'separate')
        model.core = Core(cfg).requires_grad_(arm != 'S')
        if arm != 'J0':
            model.anchor = anchor.requires_grad_(False)
        if arm == 'prefix':
            for part in (anchor.input_projection, anchor.answer_projection, anchor.answer_head):
                part.requires_grad_(True)
            model.core_heads = nn.Linear(cfg.internal_width, len(tasks.ANSWERS))
            model.reference = TextDecoder(cfg, _reference_vocab())
        else:
            for lang in LANGS:
                tok = d13_data.tokenizer(lang)
                encoder = TextEncoder(cfg, tok)
                if arm == 'J0':
                    encoder.validity_head = _AllValid()
                model.add_module('encoder_' + lang, encoder)
                model.add_module('decoder_' + lang, TextDecoder(cfg, tok))
    return model.to(device)


def _run(model, slots):
    contexts = [Context(str(i), str(i), 1) for i in range(len(slots.valid))]
    return unroll(model.core, model.config, slots, contexts, fixed_depth=DEPTH)


def _prefix(model, inputs, gold, ids, answers, states):
    # 13B2 core objective with empty memory and shared Anchor projections.
    result = _run(model, inputs)
    logits = torch.stack([model.core_heads(s.state.mean(1)) for s in result.steps], 1)
    labels = torch.tensor([[tasks.ANSWERS.index(s) for s in row] + [-100] * (DEPTH - len(row))
                           for row in states], device=ids.device)
    state_ce = F.cross_entropy(logits.transpose(1, 2), labels, reduction='none')
    read = result.steps[0].read
    tokens = model.reference.tokenizer.batch(answers).to(ids.device)
    return (F.cross_entropy(model.anchor.classify(result.answer), ids)
            + alignment(result.answer, gold).mean()
            + masked_mean(state_ce, labels != -100).mean()
            + F.binary_cross_entropy(read, torch.zeros_like(read))
            + language_loss(model.reference(gold, tokens[:, :-1]), tokens[:, 1:]).mean())


def _predicted(slots, logits):
    mask = (logits >= 0).scatter(1, logits.argmax(1, keepdim=True), True)
    return Slots(slots.values.masked_fill(~mask[..., None], 0), mask)


def loss(model, arm, batch, src, dst):
    if arm != model.arm or src not in LANGS or dst not in LANGS or len(batch) != model.config.batch:
        raise ValueError('Wrong arm, route or batch size')
    if any(t['family'] not in ('graph', 'variables') or len(t.get('labels', ())) > 2 for t in batch):
        raise ValueError('Outside the 14A task population')
    device = model.core.initial.device
    answers, states = zip(*(tasks.execute(t) for t in batch))
    if arm != 'J0':
        fields = pad_fields([tasks.structured_rows(t, 32) for t in batch], 32)
        ids = torch.tensor([tasks.ANSWERS.index(a) for a in answers], device=device)
        inputs, gold = model.anchor.inputs(fields), model.anchor.answers(ids)
        if arm == 'prefix':
            return _prefix(model, inputs, gold, ids, answers, states)

    encoder = model.get_submodule('encoder_' + src)
    decoder = model.get_submodule('decoder_' + dst)
    tokens = encoder.tokenizer.batch([tasks.render(t, src, 0) for t in batch])
    if tokens.size(1) > INPUT_LENGTH or (tokens == Tokenizer.UNK).any():
        raise ValueError('Input overflow or unknown word')
    slots, logits = encoder(F.pad(tokens, (0, INPUT_LENGTH - tokens.size(1))).to(device))
    target = decoder.tokenizer.batch([d13_data.answer(a, dst) for a in answers]).to(device)

    def ce(answer):
        return language_loss(decoder(answer, target[:, :-1]), target[:, 1:]).mean()

    if arm == 'J0':
        return ce(_run(model, slots).answer)
    local = (alignment(slots, inputs).mean()
             + F.binary_cross_entropy_with_logits(logits, inputs.valid.float()) + ce(gold))
    if arm == 'S':
        return local
    return local + ce(_run(model, _predicted(slots, logits)).answer)
