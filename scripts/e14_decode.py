"""Solver-free greedy decoding for synthetic 14A validation."""
import torch
from torch.nn import functional as F

from scripts import e14_lm, e14_mod
from trashpanda.cognition import tasks
from trashpanda.cognition.language import Tokenizer


@torch.inference_mode()
def decode(model, batch, src, dst):
    """Return (text, exhausted) in input order for an evaluation batch."""
    if model.training or src not in e14_mod.LANGS or dst not in e14_mod.LANGS:
        raise ValueError('Expected an eval model and a supported route')
    if model.arm in ('M', 'M+'):
        return _lm_decode(model.lm, batch, src, dst)
    return _decode_answer(model, _source_answer(model, batch, src), dst)


@torch.inference_mode()
def decode_destinations(model, batch, src):
    """Share a single source pass within one immutable evaluation batch only."""
    if model.training or src not in e14_mod.LANGS:
        raise ValueError('Expected an eval model and a supported source')
    answer = _source_answer(model, batch, src)
    return {dst: _decode_answer(model, answer, dst) for dst in e14_mod.LANGS}


def _source_answer(model, batch, src):
    if model.arm not in ('S', 'J', 'J0'):
        raise ValueError('Unsupported validation arm')

    encoder = model.get_submodule('encoder_' + src)
    tokens = encoder.tokenizer.batch([tasks.render(t, src, 0) for t in batch])
    if tokens.size(1) > e14_mod.INPUT_LENGTH or (tokens == Tokenizer.UNK).any():
        raise ValueError('Input overflow or unknown word')
    tokens = F.pad(tokens, (0, e14_mod.INPUT_LENGTH - tokens.size(1)))
    slots, logits = encoder(tokens.to(model.core.initial.device))
    if model.arm != 'J0':
        slots = e14_mod._predicted(slots, logits)
    return e14_mod._run(model, slots).answer


def _decode_answer(model, answer, dst):
    decoder = model.get_submodule('decoder_' + dst)
    return [(out.text, out.exhausted) for out in decoder.decode(answer)]


@torch.inference_mode()
def decode_cached(model, batch, src, dst, *, max_batch=512):
    """Decode M/M+ with a fresh native KV cache per equal-length chunk."""
    if max_batch < 1:
        raise ValueError('Expected positive max_batch')
    if (model.training or model.arm not in ('M', 'M+')
            or src not in e14_lm.LANGS or dst not in e14_lm.LANGS):
        raise ValueError('Expected an eval M/M+ model and a supported route')
    groups = {}
    for i, task in enumerate(batch):
        prefix = e14_lm.prompt(task, src, dst)
        groups.setdefault(len(prefix), []).append((i, prefix))

    outputs = [None] * len(batch)
    for group in groups.values():
        for start in range(0, len(group), max_batch):
            indices, prefixes = zip(*group[start:start + max_batch])
            for i, result in zip(indices, _cached_group(model.lm, prefixes), strict=True):
                outputs[i] = result
    return outputs


def _cached_group(lm, prefixes):
    device = next(lm.parameters()).device
    tokens = torch.tensor(prefixes, device=device)
    cache = None

    def step(previous):
        nonlocal cache
        inputs = tokens if previous is None else previous[:, None]
        out = lm(input_ids=inputs, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = getattr(out, 'past_key_values', None)
        if cache is None:
            raise ValueError('Missing decoder KV cache')
        return out.logits[:, -1]

    return _greedy(len(prefixes), device, step)


def _lm_decode(lm, batch, src, dst):
    device = next(lm.parameters()).device
    prompts = [e14_lm.prompt(t, src, dst) for t in batch]
    pad = e14_lm.IDS['<pad>']
    tokens = torch.tensor([p + [pad] * (e14_lm.CONTEXT - len(p)) for p in prompts], device=device)
    rows = torch.arange(len(batch), device=device)
    pos = torch.tensor([len(p) - 1 for p in prompts], device=device)

    def step(previous):
        if previous is not None:
            pos.add_(1)
            tokens[rows, pos] = previous
        # Causal attention hides right padding; each row predicts at its own frontier.
        return lm(input_ids=tokens, use_cache=False).logits[rows, pos]

    return _greedy(len(batch), device, step)


def _greedy(size, device, step):
    pad, bos, eos = (e14_lm.IDS[w] for w in ('<pad>', '<bos>', '<eos>'))
    finished = torch.zeros(size, device=device, dtype=torch.bool)
    generated = []
    token = None
    for _ in range(e14_lm.GENERATION):
        logits = step(token)
        if not torch.isfinite(logits).all():
            raise ValueError('Nonfinite decoder output')
        logits[:, [pad, bos]] = -torch.inf
        token = logits.argmax(-1).masked_fill(finished, pad)
        generated.append(token)
        finished |= token == eos
        if finished.all():
            break

    outputs = []
    for row in torch.stack(generated, 1).tolist():
        end = row.index(eos) if eos in row else len(row)
        outputs.append((' '.join(e14_lm.VOCAB[i] for i in row[:end]), end == len(row)))
    return outputs
