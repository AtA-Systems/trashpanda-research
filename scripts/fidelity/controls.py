"""Fixed-partner interventions on the M1 tensor boundary."""
import torch

from trashpanda.cognition.interfaces import Context, LANGUAGES, Slots
from trashpanda.cognition.runtime import unroll
from trashpanda.cognition.tasks import ANSWERS
from trashpanda.cognition.training import pad_fields
from .worlds import cell

INPUTS = ('structured', *LANGUAGES)
PATHS = (*INPUTS, 'en_mask', 'es_mask', *(f'{s}_shuffle' for s in INPUTS),
         *(f'{s}_bypass' for s in INPUTS), 'answer')


def reference_mask(encoder, texts, valid):
    # encode() has already zeroed false negatives. Recover the full values first.
    tokens = encoder.tokenizer.batch(texts).to(encoder.embedding.weight.device)
    slots, _ = encoder(tokens)
    return Slots(slots.values, valid).checked(valid.size(1), slots.values.size(2))


@torch.no_grad()
def evaluate_batch(system, rows):
    if (system.training or len(rows) < 2 or len({r['world'] for r in rows}) != len(rows)
            or len({cell(r) for r in rows}) != 1):
        raise ValueError('Need eval mode and distinct matched shuffle partners')
    cfg = system.config
    contexts = [Context(r['world'], f"{r['world']}:{r['template']}", 1) for r in rows]
    fields = pad_fields([r['fields'] for r in rows], cfg.wire.input_slots)
    ref = system.anchor.inputs(fields)
    out = [{} for _ in rows]

    def decode(name, answer, mask):
        errors = (mask != ref.valid).sum(1).tolist()
        for entry, count in zip(out, errors, strict=True):
            entry[name] = {'mask_errors': count}
        for lang in LANGUAGES:
            decoded = getattr(system, 'decoder_' + lang).decode(answer)
            for entry, result in zip(out, decoded, strict=True):
                entry[name][lang] = None if result.exhausted else result.text

    def run(name, x):
        result = unroll(system.core, cfg, x, contexts, memory=None, fixed_depth=8)
        if any(e.iterations != 8 or e.reads or e.status != 'finished' for e in result.episodes):
            raise ValueError('Unexpected execution trace')
        decode(name, result.answer, x.valid)

    indices = torch.tensor([ANSWERS.index(r['answer']) for r in rows])
    decode('answer', system.anchor.answers(indices), ref.valid)
    for src in INPUTS:
        x = ref
        if src != 'structured':
            encoder = getattr(system, 'encoder_' + src)
            texts = [r['text'][src] for r in rows]
            x = encoder.encode(texts)
            run(src + '_mask', reference_mask(encoder, texts, ref.valid))
        run(src, x)
        run(src + '_shuffle', Slots(x.values.roll(-1, 0), x.valid.roll(-1, 0)))
        pooled = x.values.sum(1, keepdim=True) / x.valid.sum(1)[:, None, None]
        n = cfg.wire.answer_slots
        bypass = Slots(pooled.expand(-1, n, -1), x.valid.new_ones((len(rows), n))).normalized()
        decode(src + '_bypass', bypass, x.valid)
    return out
