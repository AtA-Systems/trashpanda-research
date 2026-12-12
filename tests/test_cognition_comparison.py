from copy import deepcopy
from pathlib import Path

import pytest
import torch

from trashpanda.cli import main
from trashpanda.cognition import artifacts, baseline, comparison, costs
from trashpanda.cognition.config import Config, resolve
from trashpanda.cognition.data import load, prepare
from trashpanda.cognition.training import System, weight_hash

pytestmark = pytest.mark.unit


def fixtures():
    modular, baselines, measurements = [], [], []
    variants = [d + ':8' for d in comparison.DIRECTIONS] + [
        'en-en:adaptive', 'encoder_swap', 'decoder_swap', 'core_swap', 'input_shuffle', 'answer_shuffle',
        'history_present', 'history_absent', 'fact_after']
    for seed in (0, 1, 2):
        rows = [dict(world=f'{seed}-w{i}', task='memory', depth=1, semantic=bool(i),
                     iterations=8, missing=not i, emitted_unknown=not i) for i in range(2)]
        observations = {name: deepcopy(rows) for name in variants}
        for row in observations['en-en:adaptive']:
            row['iterations'] = 4
        modular.append(dict(schema='trashpanda.cognition.report.v1', seed=seed, data=f'data-{seed}', split='test', protocol='research', observations=observations,
                            seed_metrics=dict(task_accuracy=.5, swap_drop=0., fact_update_accuracy=.5,
                                              episodic_gain=0., missing_unknown_accuracy=1.,
                                              adaptive_accuracy_drop=0., adaptive_iteration_reduction=.5,
                                              input_shuffle_drop=0., answer_shuffle_drop=0.)))
        measurements.append(dict(schema='trashpanda.cognition.cost.v1', plan='plan', seed=seed, data=f'data-{seed}', training_flops_estimate=10.,
                                 validation_flops=2., execution_seconds=1., inference={'observed': True}))
        for budget in ('parameter', 'wall'):
            for retrieval in (False, True):
                baselines.append(dict(schema='trashpanda.cognition.baseline.v1', plan='plan', seed=seed, data=f'data-{seed}', split='test', budget=budget,
                                      retrieval=retrieval, model_sha256='weights',
                                      cost=dict(training_flops=10., validation_flops=2., execution_seconds=1., parameters=10,
                                                inference_flops={'en-en': 2}),
                                      observations={d: deepcopy(rows) for d in comparison.DIRECTIONS}))
    return modular, baselines, measurements


def test_world_grouped_and_seed_uncertainty_are_distinct_reproducible():
    rows = [dict(seed=seed, world=f'w{world}', semantic=float(world))
            for seed in (0, 1, 2) for world in (0, 1) for _ in range(2)]
    result = comparison.uncertainty(rows)
    assert result == comparison.uncertainty(list(reversed(rows)))
    assert result['seed_mean'] == .5
    assert result['world_grouped']['clusters'] == 6
    assert result['between_seed']['ci'] == (.5, .5)
    with pytest.raises(ValueError, match='three seeds'):
        comparison.uncertainty(rows[:4])


def test_complete_comparison_honors_pairing_and_failed_historical_gates(tmp_path):
    modular, baselines, measurements = fixtures()
    report = comparison.aggregate(modular, baselines, measurements)
    # Exercise the CLI's strict output writer, not just the in-memory metrics.
    artifacts.write_json(tmp_path / 'comparison.json', report)
    assert set(report['modular']['en-en:8']['seed_values']) == {'0', '1', '2'}
    assert report['historical_gates']['task'] is False
    assert report['historical_gates']['memory'] is False
    assert report['modular_interventions']['adaptive_iteration_reduction']['seed_mean'] == .5
    for entry in report['comparisons'].values():
        assert entry['en-en']['baseline_minus_modular']['seed_mean'] == 0
    with pytest.raises(ValueError, match='both budgets'):
        comparison.aggregate(modular, baselines[:-1], measurements)
    broken = deepcopy(baselines)
    broken[0]['observations']['en-en'].reverse()
    with pytest.raises(ValueError, match='order'):
        comparison.aggregate(modular, broken, measurements)
    broken = deepcopy(baselines)
    broken[0]['data'] = 'wrong'
    with pytest.raises(ValueError, match='identities'):
        comparison.aggregate(modular, broken, measurements)


def test_compare_cli_rejects_missing_evidence_before_output(tmp_path):
    path = tmp_path / 'bad.json'
    artifacts.write_json(path, {})
    output = tmp_path / 'report'
    assert main(['cognition', 'compare', '--modular', str(path), '--baselines', str(path),
                 '--costs', str(path), '--output', str(output)]) == 2
    assert not output.exists()


def test_cost_instrumentation_counts_backward_and_does_not_train(tmp_path):
    from trashpanda.config import ModelConfig
    from trashpanda.data import SequenceReader
    from trashpanda.model import build_model
    torch.set_num_threads(1)
    source = tmp_path / 'data'
    prepare(source, Config())
    _, vocabulary, data = load(source)
    baseline.prepare_baseline(source, tmp_path / 'baseline', retrieval=True, context_length=32)
    tok = baseline.tokenizer(vocabulary)
    model = build_model(ModelConfig(len(tok), 1, 32, 64, 32, 4), seed=0)
    before = {key: value.detach().clone() for key, value in model.state_dict().items()}
    result = costs.lm_update_flops(model, SequenceReader(tmp_path / 'baseline/tokens'), batch=4, microbatch=2)
    assert result['training_flops_per_update'] > 0 and result['operations']
    assert all(torch.equal(value, before[key]) for key, value in model.state_dict().items())
    system = System(Config(), vocabulary)
    before = weight_hash(system)
    measured = costs.cognition_training_estimate(system, data, samples_per_stage=2)
    assert measured['training_flops_estimate'] > 0 and measured['validation_flops'] > 0
    assert len(measured['stages']) == 11 and weight_hash(system) == before


def test_inference_flops_include_all_variants_without_modifying_weights(tmp_path):
    from trashpanda.cognition.evaluate import evaluate
    torch.set_num_threads(1)
    path = tmp_path / 'data'
    prepare(path, Config())
    _, vocabulary, data = load(path)
    config = resolve('latent-core-research', dict(wire=Config().to_dict()['wire'], internal_width=32,
                                                replacement_width=64, working_slots=8, ffn_width=64))
    system = System(config, vocabulary).eval()
    # Bound the mechanics fixture without claiming learned quality: immediate
    # EOS avoids profiling eight untrained decoder steps for every intervention.
    with torch.no_grad():
        for decoder in (system.decoder_en, system.decoder_es, system.replacement_decoder):
            decoder.output.weight.zero_()
            decoder.output.bias.zero_()
            decoder.output.bias[decoder.tokenizer.EOS] = 20
    before = weight_hash(system)
    reference = evaluate(system, data, 'test', protocol='research')
    measured = costs.cognition_inference_estimate(system, data, reference, sample_worlds=30)
    assert set(measured['variants']) == set(reference['variants'])
    assert all(v['full_cohort_flops_estimate'] > 0 for v in measured['variants'].values())
    assert weight_hash(system) == before
