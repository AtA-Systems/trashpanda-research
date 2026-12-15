from itertools import combinations, permutations

import pytest

from scripts import d13_data as corpus, query_data, role_data
from trashpanda.cognition import tasks
from trashpanda.cognition.language import TextDecoder


@pytest.mark.parametrize('lang,other', [('en', 'es'), ('es', 'en')])
def test_grammar(lang, other):
    tok = corpus.tokenizer(lang)
    assert tok is not corpus.tokenizer(lang)
    assert tok.identity == corpus.tokenizer(lang).identity != corpus.tokenizer(other).identity
    assert corpus.SYMBOLS == tasks.ENTITIES + tasks.VALUES
    assert not set(tok.words).intersection({'copy', 'copia', 'observe', 'recuerda', 'unknown'})
    assert tok.batch(['unseen'])[0].tolist() == [tok.BOS, tok.UNK, tok.EOS]
    for symbol in corpus.SYMBOLS:
        text = corpus.answer(symbol, lang)
        words = text.split()
        ids, = tok.batch([text]).tolist()
        assert len(ids) == len(words) + 2 <= TextDecoder.MAX_OUTPUT == 8
        assert ids == [tok.BOS, *(tok.ids[w] for w in words), tok.EOS]
        assert tok.UNK not in ids
        assert corpus.parse(text, lang) == (symbol, True)
        for malformed in (symbol, text[:-1], text + '.', text.lower(), corpus.answer(symbol, other)):
            assert corpus.parse(malformed, lang) == (symbol, False)
        for invalid in ('', 'e8', 'v10', 'xe2', 'e1x', text + ' e3', text + ' ' + symbol, 'e3/v4'):
            assert corpus.parse(invalid, lang) == (None, False)
    with pytest.raises(ValueError):
        corpus.answer('unknown', lang)


def test_exact_phrases_and_type_agreement():
    assert corpus.answer('e4', 'en') == 'The destination is e4.'
    assert corpus.answer('e4', 'es') == 'El destino es e4.'
    assert corpus.answer('v3', 'en') == 'The value is v3.'
    assert corpus.answer('v3', 'es') == 'El valor es v3.'
    assert corpus.parse('The destination is v3.', 'en') == ('v3', False)
    assert corpus.parse('El valor es e4.', 'es') == ('e4', False)


def test_finite_support():
    scored, trained = corpus.history()
    one = {query_data.fact_id(dict(family='graph', edges=[[root, x, a], [root, y, b]]))
           for root in tasks.ENTITIES for x, y in combinations(tasks.LABELS, 2)
           for a, b in permutations(tasks.ENTITIES, 2) if root not in (a, b)}
    lookup = {query_data.fact_id(dict(family='variables', instructions=[
        ['set', k, v] for k, v in zip(keys, values, strict=True)]))
        for keys in combinations(tasks.ENTITIES, 3) for values in permutations(tasks.VALUES, 3)}
    assert (len(one), len(one & scored), len(one - scored - trained)) == (9408, 1170, 334)
    assert (len(lookup), len(lookup & scored), len(lookup - scored - trained)) == (18816, 1433, 3465)


def test_replay_isolation_and_templates():
    data = corpus.generate()
    assert data == corpus.generate()
    report = corpus.audit(data)
    assert report['distinct_facts'] == 3 * 4 * (512 * 2 + 128 + 256)
    assert report['max_input'] == 32
    scored, trained = corpus.history()
    seen = set(scored)
    for split, count in dict(en=512, es=512, validation=128, test=256).items():
        assert tuple(data[split]) == role_data.GROUPS[:4]
        for group, rows in data[split].items():
            assert len(rows) == count
            for a, b, r, i in rows:
                key = 'instructions' if group == 'variables' else 'edges'
                assert a[key] == b[key]
                if group == 'variables':
                    assert a['target'] != b['target']
                else:
                    assert a['start'] == b['start']
                    assert len(a['labels']) == (1 if group == 'one' else 2)
                    assert [j for j, (x, y) in enumerate(zip(a['labels'], b['labels'], strict=True))
                            if x != y] == [int(group == 'late')]
                    if group != 'one':
                        labels = {label for _, label, _ in a[key]}
                        assert (sum(map(tasks.LABELS.index, labels)) % 4 == 0) == (split == 'test')
                for t in (a, r, i):
                    assert dict(t, **{key: a[key]}) == a
                    fact = query_data.fact_id(dict(t, **{key: t[key][::-1]}))
                    assert fact not in seen
                    seen.add(fact)
                    if (split in ('validation', 'test') and group != 'one') or (split == 'test' and t is a):
                        assert fact not in trained
            for task in rows[0]:
                for lang in ('en', 'es'):
                    texts = [tasks.render(task, lang, template) for template in (0, 1)]
                    assert texts[0] != texts[1]
                    assert all(tasks.parse(text, lang) == task for text in texts)
                    tok = corpus.tokenizer(lang)
                    assert not (tok.batch(texts) == tok.UNK).any()
    data['es']['one'][0] = data['en']['one'][0]
    with pytest.raises(ValueError, match='collision'):
        corpus.audit(data)
