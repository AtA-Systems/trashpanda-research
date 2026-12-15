"""13D v1: controlled answer grammar and isolated fact/query quartets."""
from functools import cache
import random
import re

from trashpanda.cognition import tasks
from trashpanda.cognition.language import TextDecoder, Tokenizer
from scripts import capacity_data, query_data, redo_data, role_data, wire_data

GRAMMAR_VERSION = '13D-v1'
SYMBOLS = tasks.ENTITIES + tasks.VALUES
GROUPS = role_data.GROUPS[:4]
COUNTS = {'test': 256, 'validation': 128, 'en': 512, 'es': 512}
SEED = 13400
_PREFIX = {'en': {'e': 'The destination is', 'v': 'The value is'},
           'es': {'e': 'El destino es', 'v': 'El valor es'}}


def answer(symbol, lang):
    if symbol not in SYMBOLS or lang not in _PREFIX:
        raise ValueError('Unsupported symbol or language')
    return f'{_PREFIX[lang][symbol[0]]} {symbol}.'


def parse(text, lang):
    """One standalone ID occurrence for meaning; exact canonical text for form.

    The caller must reject exhausted generations before scoring either metric.
    """
    if lang not in _PREFIX:
        raise ValueError('Unsupported language')
    ids = re.findall(r'\b[ev]\d+\b', text)
    if len(ids) != 1 or ids[0] not in SYMBOLS:
        return None, False
    return ids[0], text == answer(ids[0], lang)


def tokenizer(lang):
    # Template 0 productions only. Include the full operand alphabets, not
    # vocabulary observed on validation, test or the second clause order.
    graph = dict(family='graph', start='e0', labels=['l0'],
                 edges=[['e0', 'l0', 'e1'], ['e0', 'l1', 'e2']])
    lookup = dict(family='variables', target='e0',
                  instructions=[['set', 'e0', 'v0'], ['set', 'e1', 'v1'], ['set', 'e2', 'v2']])
    words = set(SYMBOLS + tasks.LABELS)
    for symbol in SYMBOLS:
        words.update(answer(symbol, lang).split())
    for task in (graph, lookup):
        words.update(tasks.render(task, lang, 0).split())
    return Tokenizer(['<pad>', '<bos>', '<eos>', '<unk>', *sorted(words)])


@cache
def history():
    """Canonical prior scored and training identities, separately."""
    # M1/12/12B graph IDs already sort edges. Their programs cannot set
    # three distinct keys, so cannot collide with a reordered 13D lookup.
    scored, trained = query_data.history(), set()
    for module in (query_data, role_data, capacity_data, wire_data, redo_data):
        prior = module.generate()
        for rows in (prior['test'], prior.get('calibration', []),
                     *prior.get('validation', {}).values()):
            scored.update(query_data.fact_id(t) for cases in rows for t in cases)
        streams = prior['train'] if module in (capacity_data, wire_data) else [prior['train']]
        trained.update(query_data.fact_id(a) for stream in streams for batch in stream
                       for a, b in batch)
    return frozenset(scored), frozenset(trained)


def generate():
    """Return unique pools; repeat training by cycling the EN/ES pools externally."""
    rng = random.Random(SEED)
    scored, trained = history()
    used = set(scored)

    def draw(split, group):
        held = split in ('validation', 'test')
        # Only 334 of 9,408 one-hop facts survive both historical filters,
        # fewer than the 1,152 needed. Protect at least every test base.
        strict = held and group != 'one'
        for _ in range(100_000):
            pair = role_data.sample(rng, group, split == 'test')
            base = query_data.fact_id(pair[0])
            if base in used or ((strict or split == 'test') and base in trained):
                continue
            cases = role_data.intervene(rng, pair)
            ids = {base, *(query_data.fact_id(t) for t in cases[2:])}
            if len(ids) != 3 or not used.isdisjoint(ids) or (strict and not trained.isdisjoint(ids)):
                continue
            used.update(ids)
            return cases
        raise ValueError(f'13D support exhausted: {split}/{group}')

    result = {split: {g: [draw(split, g) for _ in range(n)] for g in GROUPS}
              for split, n in COUNTS.items()}
    audit(result)
    return result


def audit(data):
    """Fail closed on contamination, invalid edits or uncovered text; report overlaps."""
    scored, trained = history()
    used = set(scored)
    vocabs = {lang: tokenizer(lang) for lang in _PREFIX}
    max_input = 0
    overlaps = {}
    if data.keys() != COUNTS.keys():
        raise ValueError('Incorrect split inventory')
    for lang, vocab in vocabs.items():
        targets = vocab.batch([answer(s, lang) for s in SYMBOLS])
        if targets.size(1) > TextDecoder.MAX_OUTPUT or (targets == vocab.UNK).any():
            raise ValueError('Invalid answer vocabulary or length')
    for split, groups in data.items():
        if groups.keys() != set(GROUPS):
            raise ValueError('Incorrect group inventory')
        overlaps[split] = {}
        for group, rows in groups.items():
            if len(rows) != COUNTS[split]:
                raise ValueError('Incorrect quartet count')
            overlap = 0
            for cases in rows:
                a, b, relevant, irrelevant = cases
                base = query_data.fact_id(a)
                ids = {base, query_data.fact_id(relevant), query_data.fact_id(irrelevant)}
                if query_data.fact_id(b) != base or len(ids) != 3 or not used.isdisjoint(ids):
                    raise ValueError('Fact collision or changed query world')
                used.update(ids)
                matches = len(trained.intersection(ids))
                overlap += matches
                if ((split == 'test' and base in trained) or
                        (split in ('validation', 'test') and group != 'one' and matches)):
                    raise ValueError('Prior training contamination')
                x, y, r, i = (tasks.execute(t)[0] for t in cases)
                if x == y or (r, i) != (y, x) or x not in SYMBOLS or y not in SYMBOLS:
                    raise ValueError('Invalid intervention')
                for task in cases:
                    for lang, vocab in vocabs.items():
                        for template in (0, 1):
                            words = tasks.render(task, lang, template).split()
                            max_input = max(max_input, len(words) + 2)
                            if len(words) + 2 > vocab.MAX_LENGTH or not all(w in vocab.ids for w in words):
                                raise ValueError('Input vocabulary or length failure')
            overlaps[split][group] = overlap
    return dict(prior_training_facts=overlaps, max_input=max_input, distinct_facts=len(used) - len(scored))
