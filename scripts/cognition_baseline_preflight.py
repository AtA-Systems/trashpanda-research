"""Fresh-process CUDA/Drive recovery and timing pilot, never a research result."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import torch

from scripts import cognition_baselines as worker
from trashpanda.cognition import artifacts, baseline, costs
from trashpanda.cognition.config import resolve
from trashpanda.cognition.data import prepare, load, identity
from trashpanda.config import ModelConfig
from trashpanda.data import SequenceReader
from trashpanda.model import build_model
from trashpanda.train import seed_everything, train


def equivalent(left, right):
    if torch.is_tensor(left):
        if left.is_floating_point():
            torch.testing.assert_close(left, right, rtol=1e-5, atol=1e-6)
        else:
            assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            equivalent(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            equivalent(a, b)
    else:
        assert left == right


def fresh_model(config):
    seed_everything(config.training.seed)
    return build_model(config.model, seed=config.training.seed, device='cuda')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('initial', 'resume'))
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--drive', type=Path, required=True)
    args = parser.parse_args()
    plan = worker.read(args.plan)
    worker.check_environment(plan)
    worker.check_source(plan)
    split = args.root / 'split'
    model_config = ModelConfig(**plan['model'])
    config = baseline.configuration(model_config, seed=97, device='cuda', output=split / 'native',
                                    max_updates=4, interval=2)
    print(f'PREFLIGHT phase={args.phase} gpu={torch.cuda.get_device_name()}', flush=True)
    if args.phase == 'initial':
        prepare(args.root / 'data', resolve('latent-core-research', {'seed': 97}))
        baseline.prepare_baseline(args.root / 'data', split / 'prepared', retrieval=True)
        _, vocabulary, _ = load(args.root / 'data')
        tok = baseline.tokenizer(vocabulary)
        if len(tok) != model_config.vocab_size:
            raise ValueError('Preflight vocabulary differs from planned model size')
        dataset = SequenceReader(split / 'prepared/tokens')
        full_config = replace(config, runtime=replace(config.runtime, output_dir=str(args.root / 'full')))
        full = train(full_config, dataset, model=fresh_model(config), tokenizer=tok)
        full_sha = worker.publish_file(full.checkpoint, args.drive / 'expected.pt')
        del full
        partial = train(config, dataset, model=fresh_model(config), tokenizer=tok, max_steps=2)
        selected = worker.selected_export(partial.model, tok, config, partial.checkpoint, split, 2)
        state = dict(plan=identity(plan), seed=97, retrieval=True, updates=2, checkpoint=str(partial.checkpoint),
                     checkpoint_sha256=worker.digest(partial.checkpoint), best={'parameter': selected, 'wall': selected},
                     elapsed=0., history=[], complete=False, expected_sha256=full_sha)
        worker.publish_boundary(split, args.drive / 'boundary', state)
        print('PREFLIGHT durable two-update boundary and uninterrupted reference verified on Drive', flush=True)
    else:
        state = worker.restore_boundary(split, args.drive / 'boundary')
        if state is None or state['plan'] != identity(plan):
            raise ValueError('Verified preflight boundary is required')
        worker.verify(args.drive / 'expected.pt', state['expected_sha256'])
        expected = torch.load(args.drive / 'expected.pt', map_location='cpu', weights_only=True)
        from transformers import PreTrainedTokenizerFast
        tok = PreTrainedTokenizerFast.from_pretrained(split / 'prepared/tokens/tokenizer', local_files_only=True)
        dataset = SequenceReader(split / 'prepared/tokens')
        resumed = train(config, dataset, tokenizer=tok, resume=state['checkpoint'])
        actual = torch.load(resumed.checkpoint, map_location='cpu', weights_only=True)
        for field in ('model', 'optimizer', 'scheduler', 'rng', 'sampler', 'state'):
            equivalent(expected[field], actual[field])
        print('PREFLIGHT fresh-process CUDA 4 versus 2/Drive/reload/2 passed', flush=True)
        del expected, actual, resumed
        pilot_config = baseline.configuration(model_config, seed=97, device='cuda', output=args.root / 'pilot',
                                               max_updates=100, interval=100)
        model = fresh_model(pilot_config)
        flop = costs.lm_update_flops(model, dataset, batch=32, microbatch=8)
        torch.cuda.synchronize()
        clock = time.perf_counter()
        pilot = train(pilot_config, dataset, model=model, tokenizer=tok)
        torch.cuda.synchronize()
        train_seconds = time.perf_counter() - clock
        if not (args.root / 'data').exists():
            prepare(args.root / 'data', resolve('latent-core-research', {'seed': 97}))
        manifest, _, data = load(args.root / 'data')
        if identity(manifest) != worker.read(split / 'prepared/baseline.json')['data_identity']:
            raise ValueError('Regenerated pilot validation data differs')
        clock = time.perf_counter()
        baseline.validation_loss(model, tok, data['validation'], retrieval=True)
        torch.cuda.synchronize()
        validation_seconds = time.perf_counter() - clock
        determinism = dict(enabled=torch.are_deterministic_algorithms_enabled(),
                           warn_only=torch.is_deterministic_algorithms_warn_only_enabled())
        if determinism != dict(enabled=True, warn_only=False):
            raise ValueError('Strict deterministic kernels are required for the pilot')
        report = dict(status='cuda_drive_resume_verified', determinism=determinism, plan=identity(plan), seed=97,
                      research_result=False, training_updates=100, training_seconds=train_seconds,
                      validation_seconds=validation_seconds, flops=flop,
                      gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                      resume_tolerance=dict(rtol=1e-5, atol=1e-6),
                      estimated_parameter_run_seconds=(train_seconds + validation_seconds) / 100 * plan['parameter_updates'])
        path = args.root / 'preflight.json'
        artifacts.write_json(path, report)
        worker.publish_file(path, args.drive / 'preflight.json')
        print('PREFLIGHT ' + json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
