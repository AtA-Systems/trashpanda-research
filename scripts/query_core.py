"""13A: fixed architecture, original core objective, two training schedules."""
from statistics import mean

import torch
from trashpanda.cognition import tasks
from trashpanda.cognition.interfaces import Context
from trashpanda.cognition.training import objective, pad_fields, stage_parameters, weight_hash
from scripts.slot_probe import decode

ARMS = ('frozen', 'repeat', 'paired')


def row(task, index):
    answer, states = tasks.execute(task)
    return dict(answer=answer, states=states, fields=tasks.structured_rows(task, 32),
                session=str(index), episode=str(index), as_of=1, expected_reads=[], records=[])


def schedule(batch, arm):
    if arm not in ARMS[1:]:
        raise ValueError('Not a training arm')
    return [pair[i if arm == 'paired' else 0] for pair in batch for i in (0, 1)]


def fit(system, batches, arm):
    params = stage_parameters(system, 'core')
    system.train()
    cfg = system.config
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    losses = []
    for batch in batches:
        rows = [row(task, i) for i, task in enumerate(schedule(batch, arm))]
        opt.zero_grad(set_to_none=True)
        loss = objective(system, 'core', rows, 8)[0].mean()
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite objective')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip, error_if_nonfinite=True)
        opt.step()
        losses.append(loss.item())
    system.eval().requires_grad_(False)
    return dict(weights=weight_hash(system), trainable=sum(p.numel() for p in params),
                updates=len(losses), first20=mean(losses[:20]), last20=mean(losses[-20:]))


@torch.no_grad()
def predict(system, pairs):
    if system.training or any(p.requires_grad for p in system.parameters()):
        raise ValueError('Not sealed')
    predictions = []
    for i in range(0, len(pairs), 16):
        batch = [q for pair in pairs[i:i+16] for q in pair]
        fields = pad_fields([tasks.structured_rows(t, 32) for t in batch], system.config.wire.input_slots)
        contexts = [Context(str(j), str(j), 1) for j in range(len(batch))]
        answers = decode(system, contexts, system.anchor.inputs(fields))
        predictions.extend([answers[j:j+2] for j in range(0, len(answers), 2)])
    return predictions
