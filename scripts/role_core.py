"""13B. Move fields, not weights, between two equally sized input banks."""
import torch
from trashpanda.cognition import tasks
from trashpanda.cognition.interfaces import Context
from trashpanda.cognition.language import Anchor
from trashpanda.cognition.runtime import unroll
from trashpanda.cognition.training import pad_fields, weight_hash

ARMS = ('mixed', 'separate')


def layout(fields, arm):
    half = fields.size(1)//2
    if arm not in ARMS or fields.size(1) % 2 or fields[:, half:].any():
        raise ValueError('Unknown layout or fact bank overflow')
    out = fields.clone()
    out[:, half:, 0] = fields[:, :half, 0].ne(0).long()*tasks.FIELDS.index('get')
    if arm == 'separate':
        out[:, half:, 4:] = fields[:, :half, 4:]
        out[:, :half, 4:] = 0
    return out


class BankedAnchor(Anchor):
    def __init__(self, config, arm):
        super().__init__(config)
        self.arm = arm

    def inputs(self, fields):
        return super().inputs(layout(fields, self.arm))


def configure(system, arm):
    before = weight_hash(system)
    anchor = BankedAnchor(system.config, arm)
    anchor.load_state_dict(system.anchor.state_dict())
    system.anchor = anchor.requires_grad_(False).eval()
    if weight_hash(system) != before:
        raise ValueError('Layout change must preserve all starting weights')
    return system


def counts(system):
    def size(module):
        return sum(p.numel() for p in module.parameters())
    parts = {name: size(m) for name, m in system.named_children()}
    return dict(modules=parts, total=size(system), projection=size(system.anchor.input_projection),
                trainable=parts['core']+parts['core_heads'],
                structured=parts['core']+parts['decoder_en']+size(system.anchor.input_projection),
                english=parts['core']+parts['encoder_en']+parts['decoder_en'])


@torch.no_grad()
def predict(system, quartets):
    if system.training or any(p.requires_grad for p in system.parameters()):
        raise ValueError('Unsealed evaluation')
    predictions = []
    for i in range(0, len(quartets), 8):
        batch = [t for group in quartets[i:i+8] for t in group]
        fields = pad_fields([tasks.structured_rows(t, 32) for t in batch], system.config.wire.input_slots)
        contexts = [Context(str(j), str(j), 1) for j in range(len(batch))]
        result = unroll(system.core, system.config, system.anchor.inputs(fields), contexts, fixed_depth=8)
        if any(e.status != 'finished' or e.iterations != 8 or e.reads for e in result.episodes):
            raise ValueError('Unexpected core execution')
        logits = torch.stack([system.core_heads(step.state.mean(1)) for step in result.steps], dim=1)
        if not torch.isfinite(logits).all():
            raise ValueError('Invalid state readout')
        decoded = system.decoder_en.decode(result.answer)
        rows = [dict(answer=None if d.exhausted else d.text, states=[tasks.ANSWERS[k] for k in states])
                for d, states in zip(decoded, logits.argmax(-1).tolist(), strict=True)]
        predictions.extend(rows[j:j+4] for j in range(0, len(rows), 4))
    return predictions
