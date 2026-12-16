"""Small synthetic CPU fixtures only; never open prepared data."""
from collections import Counter
import json
import random

import pytest

from scripts import e14_inventory as inv, role_data


def pools():
    rng = random.Random(907)
    return {s: {g: [role_data.sample(rng, g, False) * (2 if s == 'validation' else 1)
                     for _ in range(5)] for g in inv.stream.data.TRAIN} for s in inv.stream.SPLITS}


def jobs():
    return [dict(key=endpoint+arm, arm=arm, sampler_seed=33, size=16, endpoint=endpoint,
                 start=4 if arm in ('S', 'J') else 0, end=4 if arm == 'prefix' else end)
            for endpoint, end in [('P', 12), ('C', 8)] for arm in ('prefix', *inv.EXPECTED)]


def test_inventory(monkeypatch):
    data = pools()
    sampler = inv.stream.Stream(data, 33, 16)
    batches = [sampler.next() for _ in range(12)]
    calls = 0
    original = inv.stream.Stream.next

    def counted(stream):
        nonlocal calls
        calls += 1
        return original(stream)

    monkeypatch.setattr(inv.stream.Stream, 'next', counted)
    report = json.loads(json.dumps(inv.inventory(data, jobs())))
    assert calls == 12
    params = report['parameters']
    assert {a: params[a]['deployed'] for a in inv.EXPECTED} == inv.EXPECTED
    assert params['M+']['training_only'] == sum(params['M+']['heads'].values()) == 1715504
    assert params['J0']['route'] == 4020027 and params['S']['route'] == 4020284
    assert params['S']['trainable'] + params['S']['modules']['core'] == params['J']['trainable']
    assert report['shapes']['maxima']['validation'] == dict(encoder=32, prompt=34, training=39, generation=42)
    trials = report['trials']
    assert trials['PS']['prefix'] == trials['PJ']['prefix'] == 'Pprefix'
    assert trials['CJ']['prefix'] == 'Cprefix'
    assert trials['PS']['stage']['rows'] == 128
    assert trials['PS']['cumulative'] == trials['PM']['stage'] == dict(
        worlds=96, unique_worlds=40, repeated_worlds=56, rows=192, unique_rows=80, repeated_rows=112)
    assert trials['CJ']['cumulative']['rows'] == 128
    for src, dst in inv.ROUTES:
        route = f'{src}-{dst}'
        rows = [t for batch, s, d in batches if (s, d) == (src, dst) for t in batch]
        entry = trials['PM+']['routes'][route]
        assert entry['unique_rows'] == len(set(map(id, rows)))
        assert entry['by_task']['early']['rows'] == 12
        x = entry['targets']
        scored = Counter()
        for i in range(0, len(rows), 16):
            batch = rows[i:i+16]
            _, labels, _ = inv.lm.encode(batch, [inv.tasks.execute(t)[0] for t in batch], src, dst, 'cpu')
            scored.update(inv.lm.VOCAB[k] for k in labels[labels != inv.lm.IGNORE].tolist())
        assert x['answer_ce']['tokens'] == scored
        assert x['ignored_ce_positions'] == 43*48
        assert x['answer_id_ce'] == Counter(inv.tasks.execute(t)[0] for t in rows)
        assert x['state_ce'] == Counter(a for t in rows for a in inv.tasks.execute(t)[1])
        assert sum(x['state_ce'].values()) + x['state_ignored'] == 8*48
        fields = [r for t in rows for r in inv.tasks.structured_rows(t, 32)]
        assert x['field_ce'] == Counter(inv.tasks.FIELDS[f] for r in fields for f in r if f)
        assert sum(x['field_ce'].values()) + x['field_ignored'] == 32*6*48
        assert x['validity_bce']['positive'] == len(fields)
        targets = {a: trials['P'+a]['routes'][route]['targets'] for a in ('prefix', *inv.EXPECTED)}
        assert targets['M']['answer_ce'] == targets['J0']['answer_ce'] == x['answer_ce']
        for a in ('J0', 'M'):
            assert not {'state_ce', 'field_ce', 'validity_bce', 'answer_id_ce'} & targets[a].keys()
        assert targets['J0']['all_valid_inputs'] == 32*48
        assert targets['prefix']['reference_ce']['<eos>'] == targets['prefix']['read_bce_zero'] == 16
        assert targets['S']['input_alignment_slots'] == targets['J']['validity_bce']['positive']
        assert targets['S']['input_alignment_slots'] + targets['prefix']['structured_valid_inputs'] == 2*len(fields)
        assert targets['J']['answer_ce']['passes'] == 2 and targets['S']['answer_ce']['passes'] == 1


def test_rejects_unexpected_split_bad_token_and_missing_prefix():
    data = pools()
    with pytest.raises(ValueError, match='training and validation'):
        inv.inventory({**data, 'extra': {}}, jobs())
    with pytest.raises(ValueError, match='prefix'):
        inv.inventory(data, [jobs()[1]])
    data['validation']['one'][0][0]['start'] = 'out-of-vocabulary'
    with pytest.raises(ValueError, match='Unknown word'):
        inv.inventory(data, jobs())
