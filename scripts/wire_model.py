"""Native width endpoints and a memory-free asymmetric execution of the M1 core."""
from dataclasses import replace
from statistics import mean
import time

import torch
from torch import nn
from torch.nn import functional as F
from trashpanda.cognition import tasks
from trashpanda.cognition.config import resolve
from trashpanda.cognition.interfaces import Slots
from trashpanda.cognition.language import Anchor, TextDecoder, Tokenizer
from trashpanda.cognition.model import Core
from trashpanda.cognition.objectives import alignment, fields_loss, language_loss, masked_mean
from trashpanda.cognition.training import pad_fields, weight_hash

WIDTHS = (256,512)
CFG = resolve('latent-core-research',dict(internal_width=512,ffn_width=2048))


def size(model):
    return sum(p.numel() for p in model.parameters())


def fields(batch):
    return pad_fields([tasks.structured_rows(t,32) for t in batch],32)


def flatten(pairs):
    return [t for pair in pairs for t in pair]


def update(opt, loss):
    if not torch.isfinite(loss):
        raise ValueError('Nonfinite loss')
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(opt.param_groups[0]['params'],1.,error_if_nonfinite=True)
    opt.step()
    return loss.item()


def endpoints(seed,width,batches,calibration):
    start = time.monotonic()
    torch.manual_seed(132100+seed)
    cfg = replace(CFG,wire=replace(CFG.wire,width=width),replacement_width=256,ffn_width=1024)
    anchor = Anchor(cfg)
    ids = torch.arange(len(tasks.ANSWERS))
    opt = torch.optim.AdamW(anchor.parameters(),lr=.001)
    for batch in batches:
        f = fields(flatten(batch))
        x = anchor.inputs(f)
        loss = fields_loss(anchor.recover(x),f,x.valid).mean()
        loss = loss + F.cross_entropy(anchor.classify(anchor.answers(ids)),ids)
        update(opt,loss)
    anchor.requires_grad_(False).eval()
    vocab = Tokenizer(['<pad>','<bos>','<eos>','<unk>',*tasks.ANSWERS])
    torch.manual_seed(132200+seed)
    decoder = TextDecoder(replace(cfg,wire=CFG.wire),vocab)
    decoder.wire = cfg.wire
    torch.manual_seed(132300+seed)
    decoder.adapter = nn.Linear(width,256)
    targets = vocab.batch([tasks.render_answer(a,'en') for a in tasks.ANSWERS])
    ideal = anchor.answers(ids)
    opt = torch.optim.AdamW(decoder.parameters(),lr=.0003)
    for _ in range(100):
        update(opt,language_loss(decoder(ideal,targets[:,:-1]),targets[:,1:]).mean())
    decoder.requires_grad_(False).eval()
    f = fields(flatten(calibration))
    x = anchor.inputs(f)
    pred = anchor.recover(x).argmax(-1)
    matches = (pred == f).all(-1) | ~x.valid
    decoded = decoder.decode(ideal)
    metrics = dict(exact=matches.all(1).float().mean().item(),
                   rows=matches[x.valid].float().mean().item(),
                   rms=x.values[x.valid].square().mean().sqrt().item(),
                   classifier=int((anchor.classify(ideal).argmax(1)==ids).sum()),
                   decoded=sum(not d.exhausted and d.text==a for d,a in zip(decoded,tasks.ANSWERS,strict=True)),
                   anchor=weight_hash(anchor),decoder=weight_hash(decoder),seconds=time.monotonic()-start,
                   projection=size(anchor.input_projection),decoder_params=size(decoder),anchor_params=size(anchor))
    return anchor, decoder, metrics


class Reader(nn.Module):
    def __init__(self,seed,iw,ow):
        super().__init__()
        torch.manual_seed(132400+seed)
        self.core = Core(CFG)
        self.head = nn.Linear(512,len(tasks.ANSWERS))
        torch.manual_seed(132500+seed)
        self.core.input_adapter = nn.Linear(iw,512)
        torch.manual_seed(132600+seed)
        self.core.answer_adapter = nn.Linear(512,ow)

    def states(self,x):
        c = self.core
        # Masked suffix and empty memory cannot contribute to cross-attention.
        n = int(x.valid.sum(1).max())
        if x.valid[:,n:].any() or not x.valid.any(1).all():
            raise ValueError('Expected nonempty left-packed rows')
        context = c.input_adapter(x.values[:,:n])+c.input_positions[:n]
        state = c.initialize(x)
        for _ in range(8):
            state = c.block(state,context,x.valid[:,:n])
            yield state

    def answer(self,state):
        c = self.core
        q = c.answer_queries.expand(state.shape[0],-1,-1)
        values = c.answer_adapter(c.answer_pool(q,state,state,need_weights=False)[0])
        return Slots(values,torch.ones(values.shape[:2],dtype=torch.bool)).normalized()

    def loss(self,inputs,outputs,batch):
        gold,trace = zip(*(tasks.execute(t) for t in batch))
        ids = torch.tensor([tasks.ANSWERS.index(a) for a in gold])
        states = list(self.states(inputs.inputs(fields(batch))))
        answer = self.answer(states[-1])
        targets = torch.tensor([[tasks.ANSWERS.index(a) for a in ts]+[-100]*(8-len(ts)) for ts in trace])
        logits = torch.stack([self.head(s.mean(1)) for s in states],dim=1)
        supervise = F.cross_entropy(logits.transpose(1,2),targets,reduction='none')
        read = self.core.read_head(states[0].mean(1)).squeeze(-1).sigmoid()
        return (F.cross_entropy(outputs.classify(answer),ids)+alignment(answer,outputs.answers(ids)).mean()
                +masked_mean(supervise,targets!=-100).mean()+F.binary_cross_entropy(read,torch.zeros_like(read)))


def fit(model,inputs,outputs,batches):
    start = time.monotonic()
    opt = torch.optim.AdamW(model.parameters(),lr=CFG.lr,weight_decay=CFG.weight_decay)
    losses = []
    for batch in batches:
        losses.append(update(opt,model.loss(inputs,outputs,flatten(batch))))
    model.requires_grad_(False).eval()
    return dict(weights=weight_hash(model),seconds=time.monotonic()-start,core=size(model.core),
                trainable=size(model),input_adapter=size(model.core.input_adapter),
                answer_adapter=size(model.core.answer_adapter),
                curve=[mean(losses[i:i+50]) for i in range(0,len(losses),50)])


@torch.no_grad()
def predict(model,inputs,outputs,decoder,pairs):
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError('Unsealed reader')
    result = []
    for i in range(0,len(pairs),16):
        batch = flatten(pairs[i:i+16])
        rows = [dict(state=[],slot=[],answer=[]) for _ in batch]
        for state in model.states(inputs.inputs(fields(batch))):
            answer = model.answer(state)
            for k,logits in [('state',model.head(state.mean(1))),('slot',outputs.classify(answer))]:
                if not torch.isfinite(logits).all():
                    raise ValueError('Nonfinite prediction')
                for r,j in zip(rows,logits.argmax(1).tolist(),strict=True):
                    r[k].append(tasks.ANSWERS[j])
            for r,d in zip(rows,decoder.decode(answer),strict=True):
                r['answer'].append(None if d.exhausted else d.text)
        result.extend(rows[j:j+2] for j in range(0,len(rows),2))
    return result
