"""Separate-seed, fresh-process CUDA storage recovery and timing pilot only."""
import argparse
import sys
import time
from pathlib import Path

import torch

from scripts import interchangeable_bits as bits
from scripts import interchangeable_bits_store as store


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase', choices=['initial', 'resume'], required=True)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--plan-sha256', required=True)
    p.add_argument('--root', type=Path, required=True)
    args = p.parse_args()
    plan = bits.read(args.plan)
    bits.check(plan, args.plan, args.plan_sha256, 'cuda')
    plan_id = bits.identity(plan)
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
                store.put_state(f'pilot-{role}-{name}', 1, dict(state, plan=plan_id))
            print('PILOT_DURABLE', role, file=sys.stderr, flush=True)
        else:
            loaded = {}
            for name, step in [('full', 4), ('half', 2)]:
                state = store.get_state(f'pilot-{role}-{name}', spec, plan_id)
                if state is None or state['step'] != step:
                    raise ValueError('Missing or incorrect pilot boundary')
                loaded[name] = state
            resumed = bits.train_part(spec, train, validation, cfg, 'cuda', resume=loaded['half'])
            for key in ('current', 'best'):
                for name in loaded['full'][key]:
                    torch.testing.assert_close(loaded['full'][key][name], resumed[key][name], rtol=1e-5, atol=1e-6)
            for key, state in loaded['full']['optimizer']['state'].items():
                for name, value in state.items():
                    torch.testing.assert_close(value.cpu(), resumed['optimizer']['state'][key][name].cpu(), rtol=1e-5, atol=1e-6)
            if loaded['full']['best_step'] != resumed['best_step']:
                raise ValueError('Pilot selection differs')
            print('FRESH_PROCESS_RESUME_PASSED', role, file=sys.stderr, flush=True)
            cfg.update(steps=dict(encoder=100, decoder=100), validate_every=100)
            start = time.perf_counter()
            timed = bits.train_part(spec, train, validation, cfg, 'cuda')
            times[role] = dict(updates=100, elapsed=time.perf_counter()-start, measured_training_seconds=timed['elapsed'])
            print('TIMING', role, times[role], file=sys.stderr, flush=True)
    if args.phase == 'resume':
        report = dict(status='cuda_store_resume_verified', research_result=False, plan=plan_id,
                      timing=times, deterministic=torch.are_deterministic_algorithms_enabled(),
                      warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
                      gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__),
                      tolerance=dict(rtol=1e-5, atol=1e-6))
        if not report['deterministic'] or report['warn_only']:
            raise ValueError('Strict determinism required')
        store.put_json('pilot', report)
        print('PILOT_COMPLETE', file=sys.stderr, flush=True)


if __name__ == '__main__':
    main()
