"""14E: frozen-parent encoder fits, local diagnostics, then validation-only integration."""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
import transformers

from scripts import (e14_lock as lock, e14e_plan as plan, e14_refit as refit,
                     e14_state as state, e14_worker as worker, e14_decode, e14_metrics)
from scripts.e14_profile import fingerprint
from trashpanda.cognition import tasks
from trashpanda.cognition.language import TextEncoder, Tokenizer
from trashpanda.cognition.training import pad_fields


def require(condition, message):
    if not condition:
        raise ValueError(message)


def make(t, parent, pools, device):
    random.seed(t['seed'])
    torch.manual_seed(t['seed'])
    role, _ = refit._fresh(t, 'cpu')
    if t['arm'] in ('depth', 'narrow'):
        # The extra layer is independently initialized. Only the narrow arm changes width.
        from trashpanda.cognition.config import resolve
        cfg = resolve('latent-core-research', dict(seed=t['seed'], device='cpu', batch=64))
        if t['arm'] == 'depth':
            block = nn.TransformerEncoderLayer(cfg.wire.width, cfg.heads, cfg.ffn_width,
                                               dropout=0., batch_first=True, norm_first=True)
            role.block = TwoLayers(role.block, block)
        else:
            role = TextEncoder(cfg, role.tokenizer, replacement=True)
    role = role.to(device)
    opt = torch.optim.AdamW(role.parameters(), lr=parent['recipe'][0], weight_decay=parent['recipe'][2], foreach=False)
    return role, opt, refit._Replay(pools, t, parent)


class TwoLayers(nn.Sequential):
    def forward(self, x, src_key_padding_mask):
        for layer in self:
            x = layer(x, src_key_padding_mask=src_key_padding_mask)
        return x


def slot_loss(predicted, target, valid, worst=False):
    mse = (predicted-target).square().mean(-1).masked_fill(~valid, 0)
    loss = (mse.sum(1)/valid.sum(1).clamp_min(1)).mean()
    if worst:
        loss = loss + mse.amax(1).mean()
    return loss, mse


def forward(role, anchor, t, batch, training=False):
    tok = role.tokenizer.batch([tasks.render(x, t['language'], 0) for x in batch])
    require(tok.size(1) <= 32 and not (tok == Tokenizer.UNK).any(), 'invalid tokenization')
    target = anchor.inputs(pad_fields([tasks.structured_rows(x, 32) for x in batch], 32))
    pred, logits = role(F.pad(tok, (0, 32-tok.size(1))).to(target.values.device))
    align, mse = slot_loss(pred.values, target.values, target.valid, training and t['arm']=='worst')
    bce = F.binary_cross_entropy_with_logits(logits, target.valid.float())
    return align+bce, mse, target.valid, logits


@torch.no_grad()
def local(role, anchor, t, pools):
    stats = {}
    for group in e14_metrics.GROUPS:
        rows = [x for quartet in pools['validation'][group][:32] for x in quartet[:2]]
        loss, mse, valid, logits = forward(role, anchor, t, rows)
        mean = mse.sum(0)/valid.sum(0).clamp_min(1)
        stats[group] = dict(loss=loss.item(), mse=mean.tolist(), valid=valid.sum(0).tolist(),
                            wrong_validity=int(((logits >= 0) != valid).sum().item()))
    result = dict(groups=stats, loss=sum(r['loss'] for r in stats.values())/len(stats),
                  max_slot_mse=max(max(r['mse']) for r in stats.values()),
                  wrong_validity=sum(r['wrong_validity'] for r in stats.values()))
    result['certified'] = plan.certified(result)
    return result


@torch.inference_mode()
def integration(model, role, src, pools):
    # A read-only view, never train a partner or provide gold fields to the core.
    def view(encoder):
        net = nn.Module()
        net.arm, net.config, net.core = 'S', model.config, model.core
        net.add_module('encoder_'+src, encoder)
        for dst in ('en', 'es'):
            net.add_module('decoder_'+dst, model.get_submodule('decoder_'+dst))
        return net.eval()
    result = {}
    for group in e14_metrics.GROUPS:
        rows = [x for quartet in pools['validation'][group][32:] for x in quartet]
        require(len(rows) == 384, 'expected 96 diagnostic quartets')
        gold = [tasks.execute(x)[0] for x in rows]
        result[group] = {}
        for version, enc in [('incumbent', model.get_submodule('encoder_'+src)), ('fresh', role)]:
            out = e14_decode.decode_destinations(view(enc), rows, src)
            result[group][version] = {d: e14_metrics._cell(out[d], gold, d) for d in ('en','es')}
    return result


def update(t, parent, role, opt, stream, anchor):
    batch = stream.next()
    if batch is None:
        return None
    opt.param_groups[0]['lr'] = plan.rate(parent, t['arm'], stream.step)
    opt.zero_grad(set_to_none=True)
    loss = forward(role, anchor, t, batch, True)[0]
    require(torch.isfinite(loss), 'nonfinite loss')
    loss.backward()
    torch.nn.utils.clip_grad_norm_(role.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    return loss.item()


def run(req, pools, device, root):
    t, base, receipt = req['trial'], req['base'], req['parent']
    require(t in plan.trials() and lock.digest(plan.trials()) == base['plan'], 'changed trial')
    parent = next(p for p in lock.jobs() if p['key'] == t['parent_key'])
    ident = receipt['identity']
    lock.check_base(ident['base'])
    require(ident['trial'] == parent and ident['step'] == parent['end'] and
            receipt['sha'] == base['parents'][parent['key']], 'wrong parent')
    saved = state._read(root/(receipt['sha']+'.pt'), ident, receipt['sha'])
    model = refit.mod.build('S', parent['seed'], device, batch_size=64).eval().requires_grad_(False)
    state._weights(model, saved['weights'])
    del saved
    anchor = model.anchor
    parent_hash = refit.module_sha(model)
    role, opt, stream = make(t, parent, pools, device)
    initial = fingerprint(role, opt)
    history, updates = [], 0
    drill = t == plan.trials()[0]
    incoming = req.get('incoming')
    if incoming:
        step = incoming['identity']['step']
        require(step == 10864 or (step == 2504 and drill), 'invalid restart point')
        identity = dict(base=base, trial=t, step=step)
        require(incoming['identity'] == identity and incoming['initial'] == initial, 'resume drift')
        history = state.restore(root/(incoming['sha']+'.pt'), model=role, opt=opt, stream=stream,
                                identity=identity, sha256=incoming['sha'])
        require(history[-1]['component'] == refit.module_sha(role) and history[-1]['parent']==parent_hash,
                'component changed')
        updates = history[-1]['updates']
        require(updates == (step-2500)//2, 'route count mismatch')
    worker.emit('ready', key=t['key'], step=stream.step, initial=initial)
    begin = time.monotonic()
    acc, count = 0., 0
    while stream.step < t['end']:
        if time.time() >= base['deadline']-240:
            raise TimeoutError('time reserve')
        value = update(t, parent, role, opt, stream, anchor)
        if value is not None:
            acc += value
            count += 1
            updates += 1
        step = stream.step
        if step not in plan.CHECKS and not (drill and step == 2504):
            continue
        seconds = time.monotonic()-begin
        role.eval()
        metrics = local(role, anchor, t, pools)
        row = dict(step=step, updates=updates, train_loss=acc/count, train_seconds=seconds,
                   parent=parent_hash, component=refit.module_sha(role), local=metrics)
        if step == t['end']:
            require(updates == 8364, 'wrong exposure')
            row['integration'] = integration(model, role, t['language'], pools)
        require(refit.module_sha(model) == parent_hash, 'changed partner')
        role.train()
        history.append(row)
        worker.emit('validation', key=t['key'], step=step, updates=updates, loss=metrics['loss'],
                    worst=metrics['max_slot_mse'], certified=metrics['certified'])
        if step in plan.SAVES or step == 2504:
            path = root/f"{t['key']}-{step}.pt"
            identity = dict(base=base, trial=t, step=step)
            sha = state.save(path, model=role, opt=opt, stream=stream, history=history, identity=identity)
            worker.publish(path, sha, identity, history, initial)
            path.unlink()
            if step == 2504:
                worker.emit('done', key=t['key'], drill=True, initial=initial, step=step)
                return
        begin, acc, count = time.monotonic(), 0., 0
    worker.emit('done', key=t['key'], initial=initial, step=stream.step, updates=updates)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--request', required=True)
    req = json.loads(parser.parse_args().request)
    base = req['base']
    require([str(torch.__version__),torch.version.cuda,transformers.__version__,sys.version.split()[0]] == lock.ENV
            and torch.cuda.device_count()==1 and torch.cuda.get_device_name()=='Tesla T4', 'environment')
    require(base['start'] <= time.time() < base['deadline']-240 and base['deadline']-base['start']<=64800,
            'expired or changed clock')
    require(worker.digest(Path('pools.json.gz')) == lock.POOLS, 'data changed')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with sdpa_kernel(SDPBackend.MATH):
        run(req, worker.load('pools.json.gz'), 'cuda', Path('state'))


if __name__ == '__main__':
    main()
