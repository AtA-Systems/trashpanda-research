"""Bounded Colab research execution with off-VM checkpoint acknowledgement.

Run `python scripts/cognition_colab.py supervise --help` locally. The remote
worker uses the canonical Trainer; it never selects on test. Only a verified
local copy authorizes the next chunk. On failure, keep the last local checkpoint
and inspect the existing session rather than allocating a replacement blindly.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tarfile
import tempfile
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


def run_command(argv, timeout=1500):
    result = subprocess.run(argv, text=True, capture_output=True, timeout=timeout)
    print(result.stdout, end='', flush=True)
    if result.returncode:
        raise RuntimeError(f'Command failed ({result.returncode}): {result.stderr[-4000:]}')
    return result.stdout


def transient_transport(error):
    message = str(error).lower()
    return isinstance(error, subprocess.TimeoutExpired) or any(token in message for token in (
        'broken pipe', 'connection reset', 'connection closed', 'http 429', 'timed out'))


def session_active(session, *, attempts=3):
    """Query ownership without treating a transient API timeout as VM loss."""
    last = None
    for attempt in range(attempts):
        try:
            result = subprocess.run(['colab', 'status', '-s', session], text=True,
                                    capture_output=True, timeout=60)
            return result.returncode == 0 and session in result.stdout
        except subprocess.TimeoutExpired as exc:
            last = exc
            if attempt + 1 < attempts:
                time.sleep(2 ** attempt)
    raise RuntimeError(f'Colab status timed out {attempts} times for {session}') from last


def recovery_archive(state, destination):
    """Build a replacement-VM payload from the latest acknowledged boundaries."""
    with tarfile.open(destination, 'w:gz', compresslevel=1) as tar:
        for seed, receipt in sorted(state['seeds'].items()):
            local = Path(receipt['local_checkpoint']).parent.parent
            boundary = Path(receipt['checkpoint']).name
            restored = dict(receipt, checkpoint=f'/content/tp77/seed-{seed}/{boundary}',
                            archive=f'/content/tp77/seed-{seed}/restored-{boundary}.tar.gz')
            payload = canonical_bytes(restored) + b'\n'
            member = tarfile.TarInfo(f'seed-{seed}/receipt.json')
            member.size = len(payload)
            member.mtime = 0
            tar.addfile(member, io.BytesIO(payload))
            tar.add(local / 'checkpoint' / boundary, arcname=f'seed-{seed}/{boundary}')
            tar.add(local / 'data', arcname=f'seed-{seed}/data')
            empty = tarfile.TarInfo(f'seed-{seed}/restored-{boundary}.tar.gz')
            empty.size = 0
            empty.mtime = 0
            tar.addfile(empty, io.BytesIO())


def recover_session(args, state):
    """Provision the frozen GPU/software stack and restore acknowledged state."""
    plan = json.loads(args.plan.read_bytes())
    if digest(args.source_archive) != plan['source_archive_sha256']:
        raise ValueError('Recovery source archive differs from the frozen plan')
    print(f'RECOVERY provisioning {args.gpu} session {args.session}', flush=True)
    run_command(['colab', 'new', '-s', args.session, '--gpu', args.gpu], timeout=300)
    run_command(['colab', 'upload', '-s', args.session, str(args.source_archive), '/content/tp77-source.tar.gz'], timeout=300)
    run_command(['colab', 'upload', '-s', args.session, str(args.plan), '/content/tp77-plan.json'], timeout=120)
    with tempfile.TemporaryDirectory() as folder:
        archive = Path(folder) / 'recovery.tar.gz'
        recovery_archive(state, archive)
        run_command(['colab', 'upload', '-s', args.session, str(archive), '/content/tp77-recovery.tar.gz'], timeout=300)
    dependencies = plan['dependencies']
    pins = ' '.join(shlex.quote(f'{name}=={version}') for name, version in dependencies.items())
    expected_gpu = shlex.quote(plan['hardware']['gpu'])
    expected_torch = shlex.quote(plan['hardware']['torch'])
    shell = f'''set -euo pipefail
rm -rf /content/trashpanda /content/tp77 /content/tp-venv
mkdir -p /content/trashpanda /content/tp77
tar -xzf /content/tp77-source.tar.gz -C /content/trashpanda
tar -xzf /content/tp77-recovery.tar.gz -C /content/tp77
python3 -m venv --system-site-packages /content/tp-venv
/content/tp-venv/bin/python -m pip install --quiet --no-deps {pins}
/content/tp-venv/bin/python -m pip install --quiet --no-deps -e /content/trashpanda
/content/tp-venv/bin/python - <<'PY'
import torch
assert torch.cuda.get_device_name() == {expected_gpu}
assert str(torch.__version__) == {expected_torch}
print(torch.cuda.get_device_name(), torch.__version__)
PY
'''
    base = ['colab', 'ssh', '-s', args.session, '-i', str(args.identity), '--']
    run_command(base + ['bash', '-lc', shell], timeout=900)
    state.setdefault('recoveries', []).append({'at': time.time(), 'session': args.session, 'gpu': args.gpu})
    print('RECOVERY restored latest acknowledged checkpoints', flush=True)


def ensure_session(args, state):
    if session_active(args.session):
        return
    if not args.source_archive:
        raise RuntimeError('Colab session is gone and --source-archive was not provided')
    recover_session(args, state)


def supervise(args):
    args.output.mkdir(parents=True, exist_ok=True)
    state_path = args.output / 'progress.json'
    state = json.loads(state_path.read_bytes()) if state_path.exists() else {
        'started': time.time(), 'seeds': {}, 'status': 'running', 'segments': []}
    plan_hash = digest(args.plan)
    if state.get('plan_sha256', plan_hash) != plan_hash:
        raise ValueError('Cannot change the plan during a run')
    state['plan_sha256'] = plan_hash
    state['status'] = 'running'
    state.pop('error', None)
    deadline = state['started'] + args.max_hours * 3600
    base = ['colab', 'ssh', '-s', args.session, '-i', str(args.identity), '--']
    worker = '/content/trashpanda/scripts/cognition_colab.py'
    drive_helper = '/content/colab_drive_checkpoint.py'
    python = '/content/tp-venv/bin/python'

    def restore_missing():
        for attempt in range(args.recovery_attempts + 1):
            try:
                ensure_session(args, state)
                write(state_path, state)
                return
            except (RuntimeError, subprocess.TimeoutExpired):
                if session_active(args.session) or attempt >= args.recovery_attempts:
                    raise
                time.sleep(2 ** attempt)
        raise AssertionError('unreachable')

    def recoverable(argv, timeout=1500):
        for attempt in range(args.recovery_attempts + 1):
            try:
                restore_missing()
                return run_command(argv, timeout=timeout)
            except (RuntimeError, subprocess.TimeoutExpired) as exc:
                active = session_active(args.session)
                transient = transient_transport(exc)
                # Remote training is receipt-idempotent: after a transport loss,
                # an in-flight worker either still owns SSH (429) or publishes
                # the same receipt. Retrying cannot authorize duplicate updates.
                if active and (not transient or attempt >= args.recovery_attempts):
                    raise
                if not active and attempt >= args.recovery_attempts:
                    raise
                time.sleep(2 ** attempt)
        raise AssertionError('unreachable')

    try:
        while any(str(seed) not in state['seeds'] or state['seeds'][str(seed)]['stage'] is not None for seed in range(3)):
            for seed in range(3):
                previous = state['seeds'].get(str(seed))
                if previous and previous['stage'] is None:
                    continue
                if time.time() >= deadline:
                    state['status'] = 'budget_paused'
                    return
                if not args.drive_root and shutil.disk_usage(args.output).free < 700_000_000:
                    raise RuntimeError('Insufficient disk for another durable checkpoint')
                if previous and args.drive_root:
                    if not previous.get('drive_archive'):
                        raise ValueError('Previous checkpoint has not been migrated to Drive')
                    verify = [python, drive_helper, 'verify', '--path', previous['drive_archive'],
                              '--sha256', previous['sha256']]
                    recoverable(base + verify, timeout=300)
                argv = [python, worker, 'remote', '--root', '/content/tp77', '--seed', str(seed),
                        '--plan', '/content/tp77-plan.json']
                if previous:
                    argv += ['--after', previous['artifact']]
                remaining = max(1, min(1200, int(deadline - time.time())))
                shell = ('export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8; '
                         f'timeout --preserve-status --signal=TERM --kill-after=120 {remaining} ' + shlex.join(argv))
                stdout = recoverable(base + ['bash', '-lc', shell])
                receipts = [line[8:] for line in stdout.splitlines() if line.startswith('RECEIPT ')]
                if not receipts:
                    raise RuntimeError('Worker did not publish a complete boundary; inspect before retry')
                receipt = json.loads(receipts[-1])
                if receipt['plan_sha256'] != plan_hash:
                    raise ValueError('Remote plan identity mismatch')
                archive = args.output / f'seed-{seed}.tar.gz'
                if args.drive_root:
                    destination = Path(args.drive_root) / f'seed-{seed}' / Path(receipt['archive']).name
                    publish = [python, drive_helper, 'publish', '--source', receipt['archive'],
                               '--sha256', receipt['sha256'], '--destination', str(destination)]
                    output = recoverable(base + publish, timeout=600)
                    drive_receipt = json.loads(next(line[6:] for line in output.splitlines() if line.startswith('DRIVE ')))
                    receipt['drive_archive'] = drive_receipt['archive']
                    receipt['drive_bytes'] = drive_receipt['bytes']
                else:
                    try:
                        run_command(['colab', 'download', '-s', args.session, receipt['archive'], str(archive)], timeout=300)
                    except (RuntimeError, subprocess.TimeoutExpired):
                        # A VM can disappear after publishing a receipt but before its
                        # archive reaches us. Restore the last acknowledged boundary
                        # and rerun this chunk; never acknowledge the lost receipt.
                        if session_active(args.session):
                            raise
                        restore_missing()
                        continue
                    destination = args.output / f'seed-{seed}' / Path(receipt['checkpoint']).name
                    checkpoint = unpack_verified(archive, destination, receipt)
                    receipt['local_checkpoint'] = str(checkpoint.resolve())
                state['seeds'][str(seed)] = receipt
                state['segments'].append({k: receipt[k] for k in ('seed', 'artifact', 'stage', 'update', 'segment_seconds', 'counters', 'selection')})
                write(state_path, state)
                archive.unlink(missing_ok=True)
                if previous and previous.get('local_checkpoint'):
                    shutil.rmtree(Path(previous['local_checkpoint']).parent.parent)
                print(f'DURABLE seed={seed} stage={receipt["stage"]} update={receipt["update"]}', flush=True)
        state['status'] = 'training_complete'
        for seed in range(3):
            while True:
                if time.time() >= deadline:
                    state['status'] = 'budget_paused'
                    return
                argv = [python, worker, 'evaluate', '--root', '/content/tp77', '--seed', str(seed),
                        '--plan', '/content/tp77-plan.json']
                remaining = max(1, min(3600, int(deadline - time.time())))
                shell = ('export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8; '
                         f'timeout --signal=TERM --kill-after=30 {remaining} ' + shlex.join(argv))
                stdout = recoverable(base + ['bash', '-lc', shell], timeout=remaining + 120)
                report = json.loads(next(line[7:] for line in stdout.splitlines() if line.startswith('REPORT ')))
                path = args.output / f'seed-{seed}-report.json'
                try:
                    run_command(['colab', 'download', '-s', args.session, report['path'], str(path)], timeout=300)
                except (RuntimeError, subprocess.TimeoutExpired):
                    if session_active(args.session):
                        raise
                    restore_missing()
                    continue
                if digest(path) != report['sha256']:
                    raise ValueError('Evaluation report hash mismatch')
                state.setdefault('reports', {})[str(seed)] = {'path': str(path.resolve()), **report}
                write(state_path, state)
                break
        state['status'] = 'three_seed_reports_complete'
    except BaseException as exc:
        state['status'] = 'interrupted'
        state['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        write(state_path, state)
        if state['status'] in ('training_complete', 'three_seed_reports_complete', 'budget_paused') and session_active(args.session):
            run_command(['colab', 'stop', '-s', args.session], timeout=120)


def progress_report(state, session, supervisor_alive):
    seeds = {seed: {'stage': value['stage'], 'update': value['update'],
                    'updates': value.get('counters', {}).get('updates')}
             for seed, value in state.get('seeds', {}).items()}
    return {'at': time.time(), 'status': state.get('status', 'not_started'),
            'session': session, 'session_active': session_active(session),
            'supervisor_alive': supervisor_alive, 'segments': len(state.get('segments', [])),
            'recoveries': len(state.get('recoveries', [])), 'seeds': seeds}


def monitor(args):
    """Report every interval and take ownership if the adopted supervisor exits."""
    state_path = args.output / 'progress.json'
    report_path = args.output / 'monitor.jsonl'
    while True:
        alive = bool(args.adopt_pid and Path(f'/proc/{args.adopt_pid}').exists())
        state = json.loads(state_path.read_bytes()) if state_path.exists() else {}
        report = progress_report(state, args.session, alive)
        with report_path.open('ab') as handle:
            handle.write(canonical_bytes(report) + b'\n')
            handle.flush()
            os.fsync(handle.fileno())
        print('MONITOR ' + json.dumps(report, sort_keys=True), flush=True)
        if state.get('status') in ('three_seed_reports_complete', 'budget_paused'):
            return
        if not alive:
            supervise(args)
            return
        time.sleep(args.interval)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest='mode', required=True)
    for mode in ('remote', 'evaluate'):
        remote_parser = subs.add_parser(mode)
        remote_parser.add_argument('--root', type=Path, required=True)
        remote_parser.add_argument('--plan', type=Path, required=True)
        remote_parser.add_argument('--seed', type=int, choices=range(3), required=True)
        remote_parser.add_argument('--after')
    for mode in ('supervise', 'monitor'):
        local = subs.add_parser(mode)
        local.add_argument('--session', required=True)
        local.add_argument('--identity', type=Path, required=True)
        local.add_argument('--plan', type=Path, required=True)
        local.add_argument('--output', type=Path, required=True)
        local.add_argument('--source-archive', type=Path)
        local.add_argument('--drive-root', help='mounted Drive directory for immutable checkpoint archives')
        local.add_argument('--gpu', default='T4')
        local.add_argument('--max-hours', type=float, default=12)
        local.add_argument('--recovery-attempts', type=int, default=3)
        if mode == 'monitor':
            local.add_argument('--interval', type=float, default=300)
            local.add_argument('--adopt-pid', type=int)
    args = p.parse_args()
    if args.mode == 'remote':
        remote(args)
    elif args.mode == 'evaluate':
        remote_evaluate(args)
    else:
        if not 0 < args.max_hours <= 12:
            p.error('--max-hours must be in (0, 12]')
        if args.recovery_attempts not in range(4):
            p.error('--recovery-attempts must be between 0 and 3')
        if args.mode == 'monitor':
            if args.interval <= 0:
                p.error('--interval must be positive')
            monitor(args)
        else:
            supervise(args)


if __name__ == '__main__':
    main()
