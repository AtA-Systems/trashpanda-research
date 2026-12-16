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
    if model.arm not in ('S', 'J', 'J0'):
        raise ValueError('Unsupported validation arm')

    encoder = model.get_submodule('encoder_' + src)
    decoder = model.get_submodule('decoder_' + dst)
    tokens = encoder.tokenizer.batch([tasks.render(t, src, 0) for t in batch])
    if tokens.size(1) > e14_mod.INPUT_LENGTH or (tokens == Tokenizer.UNK).any():
        raise ValueError('Input overflow or unknown word')
    tokens = F.pad(tokens, (0, e14_mod.INPUT_LENGTH - tokens.size(1)))
    slots, logits = encoder(tokens.to(model.core.initial.device))
    if model.arm != 'J0':
        slots = e14_mod._predicted(slots, logits)
    answer = e14_mod._run(model, slots).answer
    return [(out.text, out.exhausted) for out in decoder.decode(answer)]


def _lm_decode(lm, batch, src, dst):
    device = next(lm.parameters()).device
    prompts = [e14_lm.prompt(t, src, dst) for t in batch]
    pad, bos, eos = (e14_lm.IDS[w] for w in ('<pad>', '<bos>', '<eos>'))
    tokens = torch.tensor([p + [pad] * (e14_lm.CONTEXT - len(p)) for p in prompts], device=device)
    rows = torch.arange(len(batch), device=device)
    pos = torch.tensor([len(p) - 1 for p in prompts], device=device)
    finished = torch.zeros_like(pos, dtype=torch.bool)
    generated = []
    for _ in range(e14_lm.GENERATION):
        # Causal attention hides right padding; each row predicts at its own frontier.
        logits = lm(input_ids=tokens, use_cache=False).logits[rows, pos]
        if not torch.isfinite(logits).all():
            raise ValueError('Nonfinite decoder output')
        logits[:, [pad, bos]] = -torch.inf
        token = logits.argmax(-1).masked_fill(finished, pad)
        generated.append(token)
        finished |= token == eos
        if finished.all():
            break
        pos += 1
        tokens[rows, pos] = token

    outputs = []
    for row in torch.stack(generated, 1).tolist():
        end = row.index(eos) if eos in row else len(row)
        outputs.append((' '.join(e14_lm.VOCAB[i] for i in row[:end]), end == len(row)))
    return outputs
