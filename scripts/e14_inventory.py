"""Offline 14B/C preflight on e14_stream.load output. No generation or fitting."""
import argparse
from collections import Counter, defaultdict
from itertools import product
import json

import numpy as np
import torch

from scripts import d13_data, e14_lm as lm, e14_mod as mod, e14_stream as stream
from trashpanda.cognition import tasks

ROUTES = tuple(product(mod.LANGS, repeat=2))
EXPECTED = {'S': 6337142, 'J': 6337142, 'J0': 6336628, 'M': 6328512, 'M+': 6328512}


def _parameters():
    def count(module):
        return sum(p.numel() for p in module.parameters())

    result = {}
    signatures = {}
    for arm in ('prefix', *EXPECTED):
        causal = arm.startswith('M')
        model = (lm if causal else mod).build(arm, 14000, 'cpu')
        parts = {name: count(child) for name, child in model.named_children()}
        if causal:
            if model.lm.get_input_embeddings().weight is not model.lm.get_output_embeddings().weight:
                raise ValueError('Untied LM embeddings')
            if (tuple(model.lm.get_input_embeddings().weight.shape) != (73, 288) or
                    model.lm.config.max_position_embeddings != lm.CONTEXT):
                raise ValueError('Unexpected LM shape')
            deployed = {'lm'}
        else:
            wire = model.config.wire
            if (wire.input_slots, wire.answer_slots, wire.width) != (32, 32, 256):
                raise ValueError('Unexpected wire shape')
            deployed = {k for k in parts if k == 'core' or k.startswith(('encoder_', 'decoder_'))}
        signatures[arm] = {k: tuple(p.shape) for k, p in model.named_parameters()
                           if k.split('.')[0] in deployed}
        union = sum(parts[k] for k in deployed)
        if union != EXPECTED.get(arm, 1703426) or sum(parts.values()) != count(model):
            raise ValueError(f'{arm}: unexpected parameter inventory')
        row = result[arm] = dict(modules=parts, stored=count(model), training_only=count(model)-union,
                                 trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))
        if not causal:
            # Stored in the inference union, not answer paths at fixed depth with empty memory.
            row['dormant_for_answer'] = {k: count(getattr(model.core, k)) for k in
                                          ('memory_adapter', 'query_head', 'read_head', 'halt_head', 'write_head')}
            row['dormant_for_answer']['memory_positions'] = model.core.memory_positions.numel()
            if hasattr(model, 'anchor'):
                row['anchor'] = {k: count(v) for k, v in model.anchor.named_children()}
                row['unused_anchor'] = ['field_head'] if arm == 'prefix' else ['field_head', 'answer_head']
        if arm == 'prefix':
            row['retained_core'] = union
            continue
        route = union if causal else parts['core'] + parts['encoder_en'] + parts['decoder_en']
        if not causal and any(parts['core'] + parts['encoder_'+s] + parts['decoder_'+d] !=
                              (4020027 if arm == 'J0' else 4020284) for s, d in ROUTES):
            raise ValueError('Unexpected route inventory')
        row.update(deployed=union, route=route, peak_trainable=max(row['trainable'],
                   result['prefix']['trainable'] if arm in ('S', 'J') else 0))
        if arm == 'M+':
            row['heads'] = {k: count(v) for k, v in model.heads.items()}
            if (row['training_only'] != 1715504 or
                    {k: v.out_features for k, v in model.heads.items()} !=
                    dict(fields=32*6*tasks.FEATURES, valid=32, states=8*16, answer=16)):
                raise ValueError('Unexpected auxiliary heads')
    if (signatures['S'] != signatures['J'] or signatures['M'] != signatures['M+'] or
            signatures['J0'] != {k: v for k, v in signatures['S'].items() if '.validity_head.' not in k} or
            max(EXPECTED.values()) * 100 > min(EXPECTED.values()) * 101):
        raise ValueError('Unmatched deployed graphs')
    return result


def _index(pools):
    if set(pools) != set(stream.SPLITS):
        raise ValueError('Expected training and validation only')
    vocab = {s: d13_data.tokenizer(s).ids for s in mod.LANGS}
    targets = {d: {a: d13_data.answer(a, d).split() + ['<eos>'] for a in lm.SYMBOLS} for d in vocab}
    if (len(lm.IDS) != 73 or lm.IDS != {w: i for i, w in enumerate(lm.VOCAB)} or
            not {'<bos>', '<eos>', '<pad>', '<src_en>', '<src_es>', '<dst_en>', '<dst_es>', '<answer>'} <= lm.IDS.keys() or
            any(len(words) != 5 or not set(words) <= vocab[d].keys() & lm.IDS.keys()
                for d in vocab for words in targets[d].values()) or
            not set(lm.SYMBOLS) <= mod._reference_vocab().ids.keys() or
            (lm.ROWS, lm.STEPS, mod.DEPTH, lm.CONTEXT, lm.GENERATION, mod.INPUT_LENGTH) != (32, 8, 8, 48, 8, 32)):
        raise ValueError('Unexpected vocabulary or fixed shapes')
    shapes = dict(vocab=len(lm.IDS), modular_vocab={s: len(v) for s, v in vocab.items()},
                  encoder=mod.INPUT_LENGTH, lm_context=lm.CONTEXT, answer_with_eos=5,
                  reference_with_eos=2, generation_budget=lm.GENERATION, maxima={})
    n = sum(len(pools[s][g]) for s in vocab for g in stream.data.TRAIN)
    # Each world occupies two consecutive rows. Zero is padding for fields, -1 for states.
    answers = np.empty((n, 2), dtype=np.int8)
    states = np.full((n, 2, lm.STEPS), -1, dtype=np.int8)
    fields = np.zeros((n, 2, 16, 6), dtype=np.int8)
    lengths = np.empty((n, 2), dtype=np.int8)
    ids, ranges = {}, {}
    i = 0
    for split in stream.SPLITS:
        held = split == 'validation'
        longest = 0
        ids[split] = {}
        for group in stream.data.TRAIN:
            begin = i
            for cases in pools[split][group]:
                if len(cases) != (4 if held else 2):
                    raise ValueError('Expected A/B pairs or validation quartets')
                for j, task in enumerate(cases):
                    for src in mod.LANGS if held else (split,):
                        words = tasks.render(task, src, 0).split()
                        if (not vocab[src].keys() >= set(words) or not lm.WORDS >= set(words) or
                                len(words)+2 > mod.INPUT_LENGTH or len(words)+4+lm.GENERATION > lm.CONTEXT):
                            raise ValueError('Unknown word or prompt overflow')
                        longest = max(longest, len(words))
                    if held:
                        continue
                    answer, trace = tasks.execute(task)
                    rows = tasks.structured_rows(task, 16)
                    if not 0 < len(trace) <= lm.STEPS or len(task.get('labels', ())) > 2:
                        raise ValueError('Invalid trace or path')
                    answers[i, j] = lm.SYMBOLS.index(answer)
                    states[i, j, :len(trace)] = [lm.SYMBOLS.index(a) for a in trace]
                    fields[i, j, :len(rows)] = rows
                    lengths[i, j] = len(words)
                if not held:
                    i += 1
            if not held:
                # Stream draws whole worlds. A singleton payload avoids copying task dictionaries.
                ids[split][group] = [(k,) for k in range(begin, i)]
                ranges[split, group] = slice(begin, i)
        shapes['maxima'][split] = dict(encoder=longest+2, prompt=longest+4,
                                       training=longest+9, generation=longest+4+lm.GENERATION)
    return shapes, ids, ranges, (answers, states, fields, lengths), targets


def _exposure(counts):
    unique = int(np.count_nonzero(counts))
    total = int(counts.sum())
    return dict(worlds=total, unique_worlds=unique, repeated_worlds=total-unique,
                rows=2*total, unique_rows=2*unique, repeated_rows=2*(total-unique))


def _hist(values, names):
    return {name: int(n) for name, n in zip(names, np.bincount(values.ravel())) if n}


def _labels(arm, dst, indices, table, targets):
    answers, states, fields, lengths = table
    n = 2 * len(indices)
    symbols = _hist(answers[indices], lm.SYMBOLS)
    out = {}
    if arm == 'prefix':
        out.update(answer_id_ce=symbols, answer_alignment_slots=32*n, read_bce_zero=n,
                   reference_ce={**symbols, '<eos>': n})
    else:
        tokens = Counter()
        for symbol, count in symbols.items():
            for word in targets[dst][symbol]:
                tokens[word] += count
        out['answer_ce'] = dict(tokens=tokens, passes=2 if arm == 'J' else 1, scored_per_pass=5*n)
        words = int(lengths[indices].sum())
        if arm.startswith('M'):
            out.update(prompt_tokens=words+4*n, padding_tokens=lm.CONTEXT*n-words-9*n,
                       ignored_ce_positions=(lm.CONTEXT-5)*n)
        else:
            out.update(encoder_tokens=words+2*n, encoder_padding=(mod.INPUT_LENGTH-2)*n-words)
    if arm in ('prefix', 'M+'):
        trace = states[indices]
        out.update(state_ce=_hist(trace[trace >= 0], lm.SYMBOLS), state_ignored=int((trace < 0).sum()))
    if arm in ('prefix', 'S', 'J', 'M+'):
        rows = fields[indices]
        valid = int(np.count_nonzero(rows[..., 0]))
        if arm == 'M+':
            out.update(answer_id_ce=symbols, field_ce=_hist(rows[rows != 0], tasks.FIELDS),
                       field_ignored=32*6*n-int(np.count_nonzero(rows)))
        else:
            valid *= 2  # separate fact and query banks, each with one valid slot per ordinary row
        if arm == 'prefix':
            out['structured_valid_inputs'] = valid
        else:
            out['validity_bce'] = dict(positive=valid, negative=32*n-valid)
            if arm != 'M+':
                out.update(input_alignment_slots=valid, gold_decoder_rows=n, gold_decoder_symbols=symbols)
    elif arm == 'J0':
        out['all_valid_inputs'] = 32*n
    return out


def inventory(pools, jobs):
    """Return JSON-ready physical stages and standalone exposure (including the fork)."""
    shapes, ids, ranges, table, targets = _index(pools)
    groups = defaultdict(list)
    prefixes = {}
    for t in jobs:
        key = t['sampler_seed'], t['size']
        groups[key].append(t)
        if t['arm'] == 'prefix':
            prefixes[key, t['endpoint']] = t
    trials = {}
    for (seed, size), group in groups.items():
        sampler = stream.Stream(ids, seed, size)
        # One replay through the longest endpoint. Every full block contains each route once.
        end = max(t['end'] for t in group)
        draws = defaultdict(list)
        for _ in range(end):
            indices, src, dst = sampler.next()
            draws[src, dst].append(indices)
        draws = {r: np.asarray(v, dtype=np.int32) for r, v in draws.items()}
        for t in group:
            arm, start, stop = t['arm'], t['start'], t['end']
            prefix = prefixes.get(((seed, size), t['endpoint'])) if arm in ('S', 'J') else None
            if (arm not in ('prefix', *EXPECTED) or t['key'] in trials or start % 4 or stop % 4 or
                    not 0 <= start < stop or start != (prefix['end'] if prefix else 0) or
                    (arm in ('S', 'J') and not prefix)):
                raise ValueError('Invalid stage boundaries, prefix or key')
            stage = np.zeros(len(table[0]), dtype=np.int64)
            cumulative = np.zeros_like(stage)
            routes = {}
            for src, dst in ROUTES:
                route = draws[src, dst]
                indices = route[start//4:stop//4].ravel()
                counts = np.bincount(indices, minlength=len(stage))
                stage += counts
                cumulative += np.bincount(route[:stop//4].ravel(), minlength=len(stage))
                routes[f'{src}-{dst}'] = dict(batches=(stop-start)//4, **_exposure(counts),
                    targets=_labels(arm, dst, indices, table, targets),
                    by_task={g: _exposure(counts[ranges[src, g]]) for g in stream.data.TRAIN})
            if stage.sum()*2 != (stop-start)*size or cumulative.sum()*2 != stop*size:
                raise ValueError('Unbalanced stream')
            trials[t['key']] = dict(arm=arm, endpoint=t['endpoint'], size=size, sampler_seed=seed,
                                    start=start, end=stop, prefix=prefix['key'] if prefix else None,
                                    stage=_exposure(stage), cumulative=_exposure(cumulative), routes=routes,
                                    cumulative_by_pool={f'{s}-{g}': _exposure(cumulative[r])
                                                        for (s, g), r in ranges.items()})
    with torch.random.fork_rng(devices=[]):
        parameters = _parameters()
    return dict(parameters=parameters, shapes=shapes, trials=trials, method=dict(
        parameters='CPU module counts, unique parameters; trainable means requires_grad, not nonzero gradients. Route is stored, including dormant core weights. Prefix retains only core for deployment.',
        shapes='Lengths including special tokens; generation is prompt plus full budget. Validation checked for rendering only.',
        exposures='Exact planned Stream replay. World = source/task/pool index; rows = A/B, ignoring destination. Routes are stage-only; cumulative includes prefix. Not measured training.',
        masks='Analytic loss positions. Answer CE counts per pass include EOS, exclude BOS/prompt/pad. J uses gold local plus predicted-mask composed CE (threshold with argmax fallback); J0 uses all slots. Prefix read target is step one. M+ uses pre-answer marker, ordinary nonzero fields and available states only.'))


if __name__ == '__main__':
    from scripts.e14_lock import jobs
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pools')
    print(json.dumps(inventory(stream.load(parser.parse_args().pools), jobs()), sort_keys=True))
