"""Bounded Colab research execution with off-VM checkpoint acknowledgement.

Run `python scripts/cognition_colab.py supervise --help` locally. The remote
worker uses the canonical Trainer; it never selects on test. Only a verified
local copy authorizes the next chunk. On failure, keep the last local checkpoint
and inspect the existing session rather than allocating a replacement blindly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tarfile
import time

from trashpanda._io import atomic_file
from trashpanda.provenance.core import canonical_bytes, verify_bundle


def write(path, value):
    atomic_file(path, lambda f: f.write(canonical_bytes(value) + b'\n'))


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def remote(args):
    import torch
    from trashpanda.cognition import artifacts
    from trashpanda.cognition.config import resolve
    from trashpanda.cognition.data import identity, load, prepare
    from trashpanda.cognition.training import Trainer

    torch.set_num_threads(1)
    plan = json.loads(args.plan.read_bytes())
    if torch.cuda.get_device_name() != plan['hardware']['gpu']:
        raise ValueError('Hardware differs from the frozen Colab plan')
    if str(torch.__version__) != plan['hardware']['torch']:
        raise ValueError('Torch version differs from frozen Colab plan')
    folder = args.root / f'seed-{args.seed}'
    folder.mkdir(parents=True, exist_ok=True)
    receipt_path = folder / 'receipt.json'
    prior = json.loads(receipt_path.read_bytes()) if receipt_path.exists() else None
    # Recover a transfer interruption without repeating already committed work.
    if prior and (prior['artifact'] != args.after or prior['stage'] is None):
        print('RECEIPT ' + json.dumps(prior), flush=True)
        return
    if args.after and not prior:
        raise ValueError('Remote state missing: restore the acknowledged local checkpoint first')
    config = resolve('latent-core-research', plan['runs'][args.seed]['config'])
    data_path = folder / 'data'
    if not data_path.exists():
        prepare(data_path, config)
    manifest, vocabulary, data = load(data_path)
    if identity(manifest) != plan['runs'][args.seed]['data_identity']:
        raise ValueError('Generated data differs from frozen split identity')
    if prior:
        trainer, _, _, parent, snapshot, cursor = artifacts.resume(Path(prior['checkpoint']))
        if trainer.config != config:
            raise ValueError('Resumed configuration differs from frozen plan')
    else:
        trainer = Trainer(config, vocabulary, data)
        parent, snapshot, cursor = None, None, None
    segment_started = time.perf_counter()
    paths, selection = [], []

    def checkpoint(t):
        nonlocal parent, snapshot
        path = folder / f'boundary-{t.index:02d}-{t.update:05d}'
        if snapshot is None or snapshot['metadata']['anchor'] != t.system.anchor_id:
            with t.system.memory(synthetic=True) as store:
                snapshot = store.snapshot()
        parent = artifacts.save_checkpoint(path, t, data_path, manifest, parent=parent,
                                           snapshot=snapshot, episode_cursor=cursor)
        paths.append(path)
        if t.best is not None:
            selection.append(dict(stage=t.stage, checkpoint_update=t.update,
                                  selected_update=t.best['update'], validation_loss=t.best['loss']))
        print(f'CHECKPOINT seed={args.seed} stage={t.stage} update={t.update} id={parent}', flush=True)

    ceiling = min(config.updates, trainer.update + config.checkpoint_every)
    trainer.run(checkpoint, until=ceiling)
    path = paths[-1]
    check = verify_bundle(path)
    if not check.ok:
        raise ValueError('Remote checkpoint failed verification')
    archive = folder / f'{path.name}.tar.gz'
    # Include data so a replacement VM can recreate the original absolute path.
    def pack(handle):
        with tarfile.open(fileobj=handle, mode='w:gz', compresslevel=1) as tar:
            tar.add(path, arcname=f'checkpoint/{path.name}')
            tar.add(data_path, arcname='data')
    atomic_file(archive, pack)
    receipt = dict(seed=args.seed, artifact=parent, stage=trainer.stage, update=trainer.update,
                   checkpoint=str(path), archive=str(archive), sha256=digest(archive),
                   counters=trainer.state()['counters'], selection=selection,
                   segment_seconds=time.perf_counter() - segment_started,
                   plan_sha256=digest(args.plan))
    write(receipt_path, receipt)
    # Only delete a previously acknowledged boundary after the next is complete.
    if prior:
        old = Path(prior['checkpoint'])
        shutil.rmtree(old)
        Path(prior['archive']).unlink(missing_ok=True)
    for intermediate in paths[:-1]:
        shutil.rmtree(intermediate)
    print('RECEIPT ' + json.dumps(receipt), flush=True)


def remote_evaluate(args):
    import torch
    from trashpanda.cognition import artifacts
    from trashpanda.cognition.data import identity, load
    from trashpanda.cognition.evaluate import evaluate

    torch.set_num_threads(1)
    folder = args.root / f'seed-{args.seed}'
    receipt = json.loads((folder / 'receipt.json').read_bytes())
    if receipt['stage'] is not None or receipt['plan_sha256'] != digest(args.plan):
        raise ValueError('Evaluation requires a completed matching training run')
    report_path = folder / 'research-report.json'
    if not report_path.exists():
        system, _, meta, _, artifact = artifacts.checkpoint_system(Path(receipt['checkpoint']))
        manifest, _, data = load(folder / 'data')
        if identity(manifest) != meta['data_identity']:
            raise ValueError('Evaluation split identity mismatch')
        report = evaluate(system.eval(), data, 'test', protocol='research')
        write(report_path, report | {'checkpoint': artifact, 'data': identity(manifest),
                                    'plan_sha256': digest(args.plan)})
    print('REPORT ' + json.dumps({'path': str(report_path), 'sha256': digest(report_path)}), flush=True)


def unpack_verified(archive, destination, receipt):
    if digest(archive) != receipt['sha256']:
        raise ValueError('Downloaded checkpoint archive hash mismatch')
    destination.mkdir(parents=True, exist_ok=False)
    with tarfile.open(archive) as tar:
        # All inputs are generated by this worker, but still reject links/escapes.
        for member in tar.getmembers():
            if member.issym() or member.islnk() or not (member.isfile() or member.isdir()):
                raise ValueError('Unexpected archive entry')
            if not (destination / member.name).resolve().is_relative_to(destination.resolve()):
                raise ValueError('Archive path escapes destination')
        tar.extractall(destination, filter='data')
    checkpoint, = (destination / 'checkpoint').iterdir()
    verified = verify_bundle(checkpoint)
    if not verified.ok or verified.artifact_id != receipt['artifact']:
        raise ValueError('Off-VM checkpoint provenance verification failed')
    # Make payloads durable before publishing the acknowledgement that permits
    # the worker to discard its older boundary.
    for path in destination.rglob('*'):
        if path.is_file():
            with path.open('rb') as handle:
                os.fsync(handle.fileno())
    for path in [*sorted((p for p in destination.rglob('*') if p.is_dir()), reverse=True), destination, destination.parent]:
        fd = os.open(path, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    return checkpoint


def supervise(args):
    args.output.mkdir(parents=True, exist_ok=True)
    state_path = args.output / 'progress.json'
    state = json.loads(state_path.read_bytes()) if state_path.exists() else {
        'started': time.time(), 'seeds': {}, 'status': 'running', 'segments': []}
    plan_hash = digest(args.plan)
    if state.get('plan_sha256', plan_hash) != plan_hash:
        raise ValueError('Cannot change the plan during a run')
    state['plan_sha256'] = plan_hash
    deadline = state['started'] + args.max_hours * 3600
    base = ['colab', 'ssh', '-s', args.session, '-i', str(args.identity), '--']
    worker = '/content/trashpanda/scripts/cognition_colab.py'
    python = '/content/tp-venv/bin/python'

    def command(argv, timeout=1500):
        result = subprocess.run(argv, text=True, capture_output=True, timeout=timeout)
        print(result.stdout, end='', flush=True)
        if result.returncode:
            raise RuntimeError(f'Command failed ({result.returncode}): {result.stderr[-4000:]}')
        return result.stdout

    try:
        while any(str(seed) not in state['seeds'] or state['seeds'][str(seed)]['stage'] is not None for seed in range(3)):
            for seed in range(3):
                previous = state['seeds'].get(str(seed))
                if previous and previous['stage'] is None:
                    continue
                if time.time() >= deadline:
                    state['status'] = 'budget_paused'
                    return
                if shutil.disk_usage(args.output).free < 700_000_000:
                    raise RuntimeError('Insufficient disk for another durable checkpoint')
                argv = [python, worker, 'remote', '--root', '/content/tp77', '--seed', str(seed),
                        '--plan', '/content/tp77-plan.json']
                if previous:
                    argv += ['--after', previous['artifact']]
                # A watchdog requests canonical optimizer-boundary interruption.
                remaining = max(1, min(1200, int(deadline - time.time())))
                shell = ('export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8; '
                         f'timeout --preserve-status --signal=TERM --kill-after=120 {remaining} ' + shlex.join(argv))
                stdout = command(base + ['bash', '-lc', shell])
                receipts = [line[8:] for line in stdout.splitlines() if line.startswith('RECEIPT ')]
                if not receipts:
                    raise RuntimeError('Worker did not publish a complete boundary; inspect before retry')
                receipt = json.loads(receipts[-1])
                if receipt['plan_sha256'] != plan_hash:
                    raise ValueError('Remote plan identity mismatch')
                archive = args.output / f'seed-{seed}.tar.gz'
                command(['colab', 'download', '-s', args.session, receipt['archive'], str(archive)], timeout=300)
                destination = args.output / f'seed-{seed}' / Path(receipt['checkpoint']).name
                checkpoint = unpack_verified(archive, destination, receipt)
                receipt['local_checkpoint'] = str(checkpoint.resolve())
                state['seeds'][str(seed)] = receipt
                state['segments'].append({k: receipt[k] for k in ('seed', 'artifact', 'stage', 'update', 'segment_seconds', 'counters', 'selection')})
                write(state_path, state)
                archive.unlink()
                if previous:
                    shutil.rmtree(Path(previous['local_checkpoint']).parent.parent)
                print(f'DURABLE seed={seed} stage={receipt["stage"]} update={receipt["update"]}', flush=True)
        state['status'] = 'training_complete'
        for seed in range(3):
            if time.time() >= deadline:
                state['status'] = 'budget_paused'
                return
            argv = [python, worker, 'evaluate', '--root', '/content/tp77', '--seed', str(seed),
                    '--plan', '/content/tp77-plan.json']
            remaining = max(1, min(3600, int(deadline - time.time())))
            shell = ('export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8; '
                     f'timeout --signal=TERM --kill-after=30 {remaining} ' + shlex.join(argv))
            stdout = command(base + ['bash', '-lc', shell], timeout=remaining + 120)
            report = json.loads(next(line[7:] for line in stdout.splitlines() if line.startswith('REPORT ')))
            path = args.output / f'seed-{seed}-report.json'
            command(['colab', 'download', '-s', args.session, report['path'], str(path)], timeout=300)
            if digest(path) != report['sha256']:
                raise ValueError('Evaluation report hash mismatch')
            state.setdefault('reports', {})[str(seed)] = {'path': str(path.resolve()), **report}
            write(state_path, state)
        state['status'] = 'three_seed_reports_complete'
    except BaseException as exc:
        state['status'] = 'interrupted'
        state['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        write(state_path, state)
        # Checkpoints are off-VM after every successful chunk. Do not stop on an
        # untransferred failure: the remote boundary may be the only latest copy.
        if state['status'] in ('training_complete', 'three_seed_reports_complete', 'budget_paused'):
            command(['colab', 'stop', '-s', args.session], timeout=120)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest='mode', required=True)
    for mode in ('remote', 'evaluate'):
        remote_parser = subs.add_parser(mode)
        remote_parser.add_argument('--root', type=Path, required=True)
        remote_parser.add_argument('--plan', type=Path, required=True)
        remote_parser.add_argument('--seed', type=int, choices=range(3), required=True)
        remote_parser.add_argument('--after')
    local = subs.add_parser('supervise')
    local.add_argument('--session', required=True)
    local.add_argument('--identity', type=Path, required=True)
    local.add_argument('--plan', type=Path, required=True)
    local.add_argument('--output', type=Path, required=True)
    local.add_argument('--max-hours', type=float, default=12)
    args = p.parse_args()
    if args.mode == 'remote':
        remote(args)
    elif args.mode == 'evaluate':
        remote_evaluate(args)
    else:
        if not 0 < args.max_hours <= 12:
            p.error('--max-hours must be in (0, 12]')
        supervise(args)


if __name__ == '__main__':
    main()
