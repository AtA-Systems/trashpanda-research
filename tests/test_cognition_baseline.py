from copy import deepcopy
from dataclasses import replace
import json

import pytest
import torch

from trashpanda.cognition import baseline
from trashpanda.cognition.config import Config
from trashpanda.cognition.data import load, prepare
from trashpanda.cognition.training import System
from trashpanda.config import ModelConfig
from trashpanda.data import SequenceReader
from trashpanda.model import build_model
from trashpanda.train import train

pytestmark = pytest.mark.unit


@pytest.fixture
def dataset(tmp_path):
    torch.set_num_threads(1)
    path = tmp_path / 'source'
    prepare(path, Config())
    _, vocabulary, data = load(path)
    return path, vocabulary, data


def test_prompt_has_no_gold_selection_or_private_future_evidence(dataset):
    _, _, data = dataset
    row = next(r for r in data['train'] if r['observation'] and r['expected_reads'])
    original = baseline.prompt(row, 'en', 'es', retrieval=True)
    changed = deepcopy(row)
    changed.update(answer='injected-gold', expected_reads=['injected-id'], fields='injected-fields', states='injected-state')
    assert baseline.prompt(changed, 'en', 'es', retrieval=True) == original
    changed['records'] += [dict(id='future', kind='fact', key='hidden-key', value='hidden-value', time=99,
                                until=None, session=None),
                           dict(id='private', kind='episode', key='private-key', value='private-value', time=0,
                                until=None, session='other')]
    assert baseline.prompt(changed, 'en', 'es', retrieval=True) == original
    assert 'memory none query' in baseline.prompt(row, 'en', 'es', retrieval=False)
    # Observed records are admitted only after their event time and in scope.
    assert 'episode key' in original
    with pytest.raises(ValueError):
        baseline.prompt(row, 'fr', 'en', retrieval=True)


def test_parameter_matching_counts_only_active_bilingual_union(dataset):
    _, vocabulary, _ = dataset
    system = System(Config(), vocabulary)
    counts = baseline.inference_parameters(system)
    assert counts['en_en'] < counts['total'] < sum(p.numel() for p in system.parameters())
    tok = baseline.tokenizer(vocabulary)
    config = baseline.matched_model(len(tok), counts['total'])
    model = build_model(config, seed=0)
    actual = sum(p.numel() for p in model.parameters())
    assert actual == config.parameter_count() and abs(actual / counts['total'] - 1) <= .1


def test_preparation_reuses_native_unpadded_shards_without_test_targets(dataset, tmp_path):
    source, vocabulary, data = dataset
    output = tmp_path / 'baseline'
    metadata = baseline.prepare_baseline(source, output, retrieval=True, context_length=32)
    reader = SequenceReader(output / 'tokens')
    assert reader.context_length == 32
    assert len((output / 'train.jsonl').read_text().splitlines()) == len(data['train']) * 4
    assert len((output / 'validation.jsonl').read_text().splitlines()) == len(data['validation']) * 4
    documents = [json.loads(line) for line in (output / 'train.jsonl').read_text().splitlines()]
    assert {r['world'] for r in documents} == {r['world'] for r in data['train']}
    assert not {r['world'] for r in documents} & {r['world'] for r in data['test']}
    assert len({r['world'] for r in documents[:8]}) > 1
    assert all(r['world'] not in r['text'] for r in documents)
    assert not (output / 'test.jsonl').exists()
    assert metadata['data_payloads'] == load(source)[0]['payloads']
    tok = baseline.tokenizer(vocabulary)
    for row in data['test']:
        for src, dst in baseline.DIRECTIONS:
            assert tok.unk_token_id not in baseline._encode(tok, baseline.prompt(row, src, dst, retrieval=True))
    assert all(tok.pad_token_id not in reader.tokens(i) for i in range(len(reader)))


def test_native_baseline_training_resume_and_validation(dataset, tmp_path):
    source, vocabulary, data = dataset
    baseline.prepare_baseline(source, tmp_path / 'baseline', retrieval=False, context_length=192)
    reader = SequenceReader(tmp_path / 'baseline/tokens')
    tok = baseline.tokenizer(vocabulary)
    config = baseline.configuration(ModelConfig(len(tok), 1, 32, 64, 192, 4), seed=0, device='cpu',
                                    output=tmp_path / 'full', max_updates=2, batch=4, microbatch=2, interval=1)
    full = train(config, reader, tokenizer=tok)
    split_cfg = replace(config, runtime=replace(config.runtime, output_dir=str(tmp_path / 'split')))
    partial = train(split_cfg, reader, tokenizer=tok, max_steps=1)
    resumed = train(split_cfg, reader, tokenizer=tok, resume=partial.checkpoint)
    assert full.state.to_dict() == resumed.state.to_dict()
    assert full.sampler.state_dict() == resumed.sampler.state_dict()
    assert all(torch.equal(a, b) for a, b in zip(full.model.parameters(), resumed.model.parameters()))
    score = baseline.validation_loss(resumed.model, tok, data['validation'][:4], retrieval=False)
    assert 0 < score < 100
    with pytest.raises(ValueError, match='validation'):
        baseline.validation_loss(resumed.model, tok, data['test'], retrieval=False)
    report = baseline.evaluate(resumed.model, tok, {'test': data['test'][:4]}, 'test', retrieval=False, seed=0)
    assert set(report['observations']) == {'en-en', 'en-es', 'es-en', 'es-es'}
    assert all(len(rows) == 4 for rows in report['observations'].values())
    assert json.loads(resumed.checkpoint.with_name('metrics.jsonl').read_text().splitlines()[-1])['targets'] == 2 * 4 * 191


def test_batched_generation_equals_single_prompts(dataset):
    _, vocabulary, data = dataset
    tok = baseline.tokenizer(vocabulary)
    model = build_model(ModelConfig(len(tok), 1, 32, 64, 192, 4), seed=1)
    rows = [baseline._encode(tok, baseline.prompt(row, 'en', 'en', retrieval=True)) for row in data['test'][:5]]
    assert baseline.decode(model, tok, rows) == [baseline.decode(model, tok, [row])[0] for row in rows]
    with pytest.raises(ValueError, match='budget'):
        baseline.decode(model, tok, [[1] * 192])
