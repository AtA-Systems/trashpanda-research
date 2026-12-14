"""13C: fresh, swappable cores; fixed M1 wire, anchor and decoder."""
from dataclasses import replace
from statistics import mean
import time

import torch
from torch import nn
from torch.utils.flop_counter import FlopCounterMode
from trashpanda.cognition import tasks
from trashpanda.cognition.interfaces import Context
from trashpanda.cognition.model import Core
from trashpanda.cognition.runtime import unroll
from trashpanda.cognition.training import objective, pad_fields, stage_parameters, weight_hash
from scripts.query_core import row, schedule

WIDTHS = (256, 512)
SHORT, LONG = 200, 800


def initialize(system, width, seed):
    cfg = replace(system.config, internal_width=width, ffn_width=4*width)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        system.core = Core(cfg)
        system.core_heads = nn.Linear(width, len(tasks.ANSWERS))
    system.config = cfg
    return system.eval().requires_grad_(False)


def endpoints(system):
    return {name:weight_hash(m) for name,m in system.named_children() if name not in ('core','core_heads')}


def backward(system, batch):
    rows = [row(t,i) for i,t in enumerate(schedule(batch, 'paired'))]
    loss = objective(system, 'core', rows, 8)[0].mean()
    if not torch.isfinite(loss):
        raise ValueError('Nonfinite loss')
    loss.backward()
    return loss.item()


def count_flops(system, batch):
    stage_parameters(system, 'core')
    system.train()
    with FlopCounterMode(display=False) as counter:
        backward(system,batch)
    system.zero_grad(set_to_none=True)
    return counter.get_total_flops()


def fit(system, batches, checkpoints, save):
    fixed = endpoints(system)
    params = stage_parameters(system, 'core')
    system.train()
    cfg = system.config
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    losses, curve, seals = [], [], {}
    start = time.monotonic()
    for i, batch in enumerate(batches,1):
        opt.zero_grad(set_to_none=True)
        losses.append(backward(system,batch))
        torch.nn.utils.clip_grad_norm_(params,cfg.grad_clip,error_if_nonfinite=True)
        opt.step()
        if i % 50 == 0:
            curve.append(mean(losses[-50:]))
        if i in checkpoints:
            seals[str(i)] = dict(seconds=time.monotonic()-start, weights=weight_hash(system))
            save(i, system)
    if endpoints(system) != fixed or len(seals) != len(checkpoints):
        raise ValueError('Unsealed checkpoint or endpoint drift')
    return dict(curve=curve, checkpoints=seals, trainable=sum(p.numel() for p in params),
                core=sum(p.numel() for p in system.core.parameters()), wire=cfg.wire.width)


@torch.no_grad()
def predict(system,pairs):
    if system.training or any(p.requires_grad for p in system.parameters()):
        raise ValueError('Unsealed model')
    output = []
    for i in range(0,len(pairs),16):
        batch = [t for pair in pairs[i:i+16] for t in pair]
        fields = pad_fields([tasks.structured_rows(t,32) for t in batch],system.config.wire.input_slots)
        contexts = [Context(str(j),str(j),1) for j in range(len(batch))]
        run = unroll(system.core,system.config,system.anchor.inputs(fields),contexts,fixed_depth=8)
        if any(e.iterations != 8 or e.reads or e.status != 'finished' for e in run.episodes):
            raise ValueError('Unexpected execution')
        rows = [dict(state=[], slot=[], answer=[]) for _ in batch]
        for step in run.steps:
            for key, logits in [('state',system.core_heads(step.state.mean(1))),
                                ('slot',system.anchor.classify(step.answer))]:
                if not torch.isfinite(logits).all():
                    raise ValueError('Nonfinite readout')
                for record, index in zip(rows,logits.argmax(1).tolist(),strict=True):
                    record[key].append(tasks.ANSWERS[index])
        for step in run.steps:
            for record, decoded in zip(rows,system.decoder_en.decode(step.answer),strict=True):
                record['answer'].append(None if decoded.exhausted else decoded.text)
        output.extend([rows[k:k+2] for k in range(0,len(rows),2)])
    return output
