"""13D matched inference. Keep quartet outcomes and per-input diagnostics raw."""
import torch

from trashpanda.cognition import tasks
from trashpanda.cognition.interfaces import Context, Slots
from trashpanda.cognition.objectives import alignment
from trashpanda.cognition.runtime import unroll
from trashpanda.cognition.training import pad_fields


LANGUAGES = ('en', 'es')
BATCH_WORLDS = 8  # Match role_core.predict.


def _encode(encoder, texts):
    tokens = encoder.tokenizer.batch(texts)
    if tokens.eq(encoder.tokenizer.UNK).any():
        raise ValueError('Unknown input token')
    full, logits = encoder(tokens.to(encoder.embedding.weight.device))
    if not torch.isfinite(logits).all() or not torch.isfinite(full.values).all():
        raise ValueError('Nonfinite encoder output')
    # Mirror TextEncoder.encode, retaining the unmasked values for alignment.
    raw = logits >= 0
    mask = raw.scatter(1, logits.argmax(1, keepdim=True), True)
    inputs = Slots(full.values.masked_fill(~mask.unsqueeze(-1), 0), mask)
    return inputs, full, raw


def _diagnose(full, raw, mask, expected, *, seed, group, template, lang, start):
    def bank(slots, span):
        return Slots(slots.values[:, span], slots.valid[:, span])

    scores = {}
    half = expected.valid.size(1) // 2
    for name, span in [('fact', slice(half)), ('query', slice(half, None))]:
        loss = alignment(bank(full, span), bank(expected, span))
        if not torch.isfinite(loss).all():
            raise ValueError('Nonfinite bank alignment')
        scores[name] = loss.tolist()
    for i, (truth, predicted, used) in enumerate(zip(
            expected.valid.tolist(), raw.tolist(), mask.tolist(), strict=True)):
        # Validity errors describe the mask actually used; retain pre-fallback bits too.
        missing = [j for j, valid in enumerate(truth) if valid and not used[j]]
        spurious = [j for j, valid in enumerate(used) if valid and not truth[j]]
        yield dict(seed=seed, group=group, world=start + i // 4, member=i % 4,
                   template=template, lang=lang, alignment={k: v[i] for k, v in scores.items()},
                   target_valid=truth, raw_valid=predicted, valid=used, exact_mask=truth == used,
                   missing=missing, spurious=spurious, forced_valid=not any(predicted))


def _run(model, inputs):
    contexts = [Context(str(i), str(i), 1) for i in range(len(inputs.valid))]
    result = unroll(model.core, model.config, inputs, contexts, fixed_depth=8)
    if any(e.status != 'finished' or e.iterations != 8 or e.reads for e in result.episodes):
        raise ValueError('Unexpected core execution')
    return result.answer


def _rows(decoded, gold, *, start, target, **keys):
    if target != 'original':
        from scripts.d13_data import parse

    correct, fidelity = [], []
    for output, symbol in zip(decoded, gold, strict=True):
        answer = output.text
        if target != 'original':
            answer, form = parse(output.text, target)
            fidelity.append(not output.exhausted and form)
        correct.append(not output.exhausted and answer == symbol)
    for i in range(0, len(gold), 4):
        quartet = decoded[i:i+4]
        yield dict(**keys, world=start + i // 4, target=target, correct=correct[i:i+4],
                   exhausted=[d.exhausted for d in quartet], texts=[d.text for d in quartet],
                   fidelity=None if target == 'original' else fidelity[i:i+4])


@torch.no_grad()
def evaluate(seed, model, parts, test, *, reference):
    """Return (quartet rows, encoder records); reference selects only structured → original."""
    modules = [model] if reference else [model, *parts.values()]
    if any(m.training or any(p.requires_grad for p in m.parameters()) for m in modules):
        raise ValueError('Unsealed evaluation')
    rows, diagnostics = [], []
    for group, worlds in test.items():
        for start in range(0, len(worlds), BATCH_WORLDS):
            quartets = worlds[start:start+BATCH_WORLDS]
            if any(len(q) != 4 for q in quartets):
                raise ValueError('Expected intervention quartets')
            batch = [t for q in quartets for t in q]
            fields = pad_fields([tasks.structured_rows(t, 32) for t in batch], model.config.wire.input_slots)
            structured = model.anchor.inputs(fields)
            gold = [tasks.execute(t)[0] for t in batch]
            keys = dict(seed=seed, group=group, start=start)

            def predict(inputs, source, template, targets):
                answer = _run(model, inputs)
                for target in targets:
                    decoder = model.decoder_en if target == 'original' else parts[f'decoder_{target}']
                    rows.extend(_rows(decoder.decode(answer), gold, **keys, source=source,
                                      template=template, target=target))

            predict(structured, 'structured', 0, ('original',) if reference else LANGUAGES)
            if reference:
                continue
            for template in (0, 1):
                for lang in LANGUAGES:
                    texts = [tasks.render(t, lang, template) for t in batch]
                    inputs, full, raw = _encode(parts[f'encoder_{lang}'], texts)
                    predict(inputs, lang, template, ('original', *LANGUAGES))
                    diagnostics.extend(_diagnose(full, raw, inputs.valid, structured, **keys,
                                                 template=template, lang=lang))
    return rows, diagnostics
