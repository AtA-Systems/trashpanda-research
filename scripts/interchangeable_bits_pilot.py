"""Separate-seed, fresh-process CUDA/Drive recovery and timing pilot only."""
import argparse
import time
from pathlib import Path

import torch

from scripts import interchangeable_bits as bits


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase', choices=['initial', 'resume'], required=True)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--plan-sha256', required=True)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--drive', type=Path, required=True)
    args = p.parse_args()
    plan = bits.read(args.plan)
    bits.check(plan, args.plan, args.plan_sha256, 'cuda')
    if not Path('/content/drive/MyDrive').is_dir():
        raise ValueError('Mounted Drive required')
    args.root.mkdir(parents=True, exist_ok=True)
    args.drive.mkdir(parents=True, exist_ok=True)
    times = {}
    for role in ('encoder', 'decoder'):
        spec = dict(id='pilot-' + role, role=role, width=96, seed=97, basis='shared')
        train = bits.make_data(role, 97, 512)
        validation = bits.make_data(role, 98, 128)
        cfg = dict(lr=.003, batch=128, steps=dict(encoder=4, decoder=4), validate_every=2)
        if args.phase == 'initial':
            full = bits.train_part(spec, train, validation, cfg, 'cuda')
            half = bits.train_part(spec, train, validation, cfg, 'cuda', until=2)
            for name, state in [('full', full), ('half', half)]:
                path = args.root / f'{role}-{name}.pt'
                torch.save(state, path)
                bits.publish(path, bits.digest(path), args.drive / path.name)
            print('PILOT_DURABLE', role, flush=True)
        else:
            loaded = {}
            for name in ('full', 'half'):
                path = args.drive / f'{role}-{name}.pt'
                bits.verify(path, bits.digest(path))
                loaded[name] = torch.load(path, map_location='cpu', weights_only=True)
            resumed = bits.train_part(spec, train, validation, cfg, 'cuda', resume=loaded['half'])
            for key in ('current', 'best'):
                for name in loaded['full'][key]:
                    torch.testing.assert_close(loaded['full'][key][name], resumed[key][name], rtol=1e-5, atol=1e-6)
            for key, state in loaded['full']['optimizer']['state'].items():
                for name, value in state.items():
                    torch.testing.assert_close(value.cpu(), resumed['optimizer']['state'][key][name].cpu(), rtol=1e-5, atol=1e-6)
            assert loaded['full']['best_step'] == resumed['best_step']
            print('FRESH_PROCESS_RESUME_PASSED', role, flush=True)
            cfg.update(steps=dict(encoder=100, decoder=100), validate_every=100)
            start = time.perf_counter()
            timed = bits.train_part(spec, train, validation, cfg, 'cuda')
            times[role] = dict(updates=100, elapsed=time.perf_counter()-start, measured_training_seconds=timed['elapsed'])
            print('TIMING', role, times[role], flush=True)
    if args.phase == 'resume':
        report = dict(status='cuda_drive_resume_verified', research_result=False, plan=bits.identity(plan),
                      timing=times, deterministic=torch.are_deterministic_algorithms_enabled(),
                      warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
                      gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__),
                      tolerance=dict(rtol=1e-5, atol=1e-6))
        if not report['deterministic'] or report['warn_only']:
            raise ValueError('Strict determinism required')
        bits.publish_json(args.root/'pilot.json', args.drive/'pilot.json', report)
        print('PILOT_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
