"""Bounded native-LM comparisons; durable Drive copies precede further chunks.

Run as `python -m scripts.cognition_baselines`. Training uses trashpanda.train;
this driver only manages fixed budgets, validation selection and publication.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import tarfile
import time

import torch

from scripts.colab_drive_checkpoint import digest, publish, verify
from trashpanda.cognition import artifacts, baseline, costs
from trashpanda.cognition.data import identity, load
from trashpanda.config import ModelConfig
from trashpanda.data import SequenceReader
from trashpanda.export import export_hf
from trashpanda.model import build_model
from trashpanda.provenance import verify_bundle
from trashpanda.train import seed_everything, train


def read(path):
    return json.loads(Path(path).read_bytes())


def check_environment(plan):
    if not torch.cuda.is_available() or torch.cuda.get_device_name() != plan['hardware']['gpu']:
        raise ValueError('The frozen T4 hardware is required; do not upgrade automatically')
    if str(torch.__version__) != plan['hardware']['torch']:
        raise ValueError('Torch differs from the frozen comparison environment')
    import importlib.metadata
    if any(importlib.metadata.version(name) != version for name, version in plan['dependencies'].items()):
        raise ValueError('Dependencies differ from the frozen comparison environment')
    if not Path('/content/drive/MyDrive').is_dir() or not os.path.ismount('/content/drive'):
        raise ValueError('Verified mounted Drive is required before training')
    torch.set_num_threads(1)
    seed_everything(0)


def check_source(plan):
    repository = Path(__file__).resolve().parents[1]
    if not plan['source_files']:
        raise ValueError('Frozen source hashes are required')
    for path, expected in plan['source_files'].items():
        resolved = (repository / path).resolve()
        if not resolved.is_relative_to(repository) or digest(resolved) != expected:
            raise ValueError('Worker source differs from frozen plan')


def source_run(root, entry):
    folder = root / 'references' / f'seed-{entry["seed"]}'
    if not (folder / 'ready.json').exists():
        source = Path(entry['drive_archive'])
        verify(source, entry['checkpoint_sha256'])
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
        with tarfile.open(source, 'r:gz') as archive:
            archive.extractall(folder, filter='data')
        checkpoint = folder / 'checkpoint/boundary-11-00000'
        checked = verify_bundle(checkpoint)
        if not checked.ok or checked.artifact_id != entry['checkpoint_id']:
            raise ValueError('Original modular checkpoint identity mismatch')
        if identity(load(folder / 'data')[0]) != entry['data_identity']:
            raise ValueError('Original split identity mismatch')
        artifacts.write_json(folder / 'ready.json', entry)
    elif read(folder / 'ready.json') != entry:
        raise ValueError('Reference receipt differs from frozen plan')
    return folder


def publish_file(path, destination):
    sha = digest(path)
    publish(path, sha, destination)
    verify(destination, sha)
    return sha


def publish_boundary(folder, drive, state):
    started = time.perf_counter()
    # Only current continuation, selected exports and reproducible inputs enter
    # the archive. Previous Drive boundary survives until the new receipt verifies.
    artifacts.write_json(folder / 'state.json', state)
    archive = folder.parent / f'{folder.name}-{state["updates"]:08d}.tar.gz'
    required = [folder / 'state.json', folder / 'prepared', Path(state['checkpoint'])]
    required += [Path(value['export']) for value in state['best'].values()]
    with tarfile.open(archive, 'w:gz', compresslevel=1) as tar:
        for path in sorted(set(required)):
            tar.add(path, arcname=str(path.relative_to(folder)))
    destination = drive / f'boundary-{state["updates"]:08d}.tar.gz'
    sha = publish_file(archive, destination)
    state['publication_seconds'] = state.get('publication_seconds', 0.) + time.perf_counter() - started
    receipt = dict(archive=str(destination), sha256=sha, updates=state['updates'], complete=state['complete'],
                   publication_seconds=state['publication_seconds'])
    latest = folder / 'latest.json'
    artifacts.write_json(latest, receipt)
    publish_file(latest, drive / 'latest.json')
    archive.unlink()
    # Retain two recovery archives; selected best exports live inside each.
    for old in sorted(drive.glob('boundary-*.tar.gz'))[:-2]:
        old.unlink()
        old.with_suffix(old.suffix + '.receipt.json').unlink(missing_ok=True)
    print('DURABLE ' + json.dumps(receipt), flush=True)


def restore_boundary(folder, drive):
    latest = drive / 'latest.json'
    if not latest.exists():
        return None
    receipt = read(latest)
    verify(Path(receipt['archive']), receipt['sha256'])
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    with tarfile.open(receipt['archive'], 'r:gz') as tar:
        tar.extractall(folder, filter='data')
    state = read(folder / 'state.json')
    state['publication_seconds'] = receipt['publication_seconds']
    references = [state['checkpoint'], *(value['export'] for value in state['best'].values())]
    if any(not Path(path).resolve().is_relative_to(folder.resolve()) for path in references):
        raise ValueError('Continuation paths must stay inside their trajectory')
    if digest(Path(state['checkpoint'])) != state['checkpoint_sha256']:
        raise ValueError('Restored native continuation checkpoint is corrupt')
    payload = torch.load(state['checkpoint'], map_location='cpu', weights_only=True)
    if type(state['updates']) is not int or payload['state']['update_step'] != state['updates']:
        raise ValueError('Continuation cursor does not match the native checkpoint')
    for value in state['best'].values():
        checked = verify_bundle(value['export'])
        if not checked.ok or checked.artifact_id != value['artifact']:
            raise ValueError('Restored selected export is corrupt')
    return state


def selected_export(model, tokenizer, config, checkpoint, folder, step):
    path = folder / f'selected-{step:08d}'
    previous_cache = model.config.use_cache
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    try:
        export_hf(model, path, config=config, tokenizer=tokenizer,
                  provenance=payload.get('extra', {}).get('provenance'))
    finally:
        model.config.use_cache = previous_cache
    checked = verify_bundle(path)
    if not checked.ok:
        raise ValueError('Selected export failed canonical provenance verification')
    return dict(export=str(path), artifact=checked.artifact_id,
                model_sha256=digest(path / 'model.safetensors'), update=step)


def run_trajectory(plan, entry, source, root, drive, retrieval, deadline, *, device='cuda', clock=time.perf_counter):
    seed = entry['seed']
    name = f'seed-{seed}-{"retrieval" if retrieval else "no-retrieval"}'
    folder, persistent = root / name, drive / name
    state = restore_boundary(folder, persistent)
    if state is None and (folder / 'state.json').exists():
        state = read(folder / 'state.json')
        if digest(Path(state['checkpoint'])) != state['checkpoint_sha256']:
            raise ValueError('Unpublished local continuation checkpoint is corrupt')
        if state['plan'] != identity(plan):
            raise ValueError('Unpublished local continuation has another plan')
        publish_boundary(folder, persistent, state)
    _, vocabulary, data = load(source / 'data')
    tok = baseline.tokenizer(vocabulary)
    model_config = ModelConfig(**plan['model'])
    if state is None:
        folder.mkdir(parents=True, exist_ok=True)
        baseline.prepare_baseline(source / 'data', folder / 'prepared', retrieval=retrieval,
                                  context_length=model_config.context_length)
        state = dict(plan=identity(plan), seed=seed, retrieval=retrieval, updates=0, checkpoint=None,
                     elapsed=0., best={}, history=[], complete=False)
    if state['plan'] != identity(plan) or state['seed'] != seed or state['retrieval'] != retrieval:
        raise ValueError('Continuation plan or treatment mismatch')
    if state['complete']:
        return state
    reader = SequenceReader(folder / 'prepared/tokens')
    config = baseline.configuration(model_config, seed=seed, device=device, output=folder / 'native',
                                    max_updates=plan['max_updates'], interval=plan['validation_every'])
    seed_everything(seed)
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    model = build_model(model_config, seed=seed, device=device)
    if 'flops' not in state:
        state['flops'] = costs.lm_update_flops(model, reader, batch=config.training.batch_size,
                                             microbatch=config.training.microbatch_size)
    if 'validation_flops_per_check' not in state:
        value, _ = costs._count(lambda: baseline.validation_loss(model, tok, data['validation'], retrieval=retrieval))
        state['validation_flops_per_check'] = value
    wall_target = entry['execution_seconds']
    last_durable = state['updates']
    while not state['complete']:
        if time.time() + 180 >= deadline:
            if state['updates'] > last_durable:
                publish_boundary(folder, persistent, state)
            raise TimeoutError('Allocation budget reached; resume verified Drive boundary later')
        step = min(plan['max_updates'], state['updates'] + plan['validation_every'])
        started = clock()
        result = train(config, reader, model=model, tokenizer=tok, resume=state['checkpoint'], max_steps=step)
        if device == 'cuda':
            torch.cuda.synchronize()
        score = baseline.validation_loss(model, tok, data['validation'], retrieval=retrieval)
        if device == 'cuda':
            torch.cuda.synchronize()
        segment = clock() - started
        state['elapsed'] += segment
        state['updates'] = result.state.update_step
        state['checkpoint'] = str(result.checkpoint)
        state['checkpoint_sha256'] = digest(result.checkpoint)
        state['peak_memory_bytes'] = max(state.get('peak_memory_bytes', 0), torch.cuda.max_memory_allocated() if device == 'cuda' else 0)
        improved = []
        for budget, eligible in (('parameter', state['updates'] <= plan['parameter_updates']),
                                 ('wall', state['elapsed'] <= wall_target)):
            if eligible and (budget not in state['best'] or score < state['best'][budget]['loss']):
                improved.append(budget)
        if improved:
            export_started = time.perf_counter()
            selected = selected_export(model, tok, config, result.checkpoint, folder, state['updates'])
            state['export_seconds'] = state.get('export_seconds', 0.) + time.perf_counter() - export_started
            for budget in improved:
                state['best'][budget] = dict(selected, loss=score, elapsed=state['elapsed'])
        state['history'].append(dict(update=state['updates'], seconds=segment, elapsed=state['elapsed'], validation_loss=score))
        state['complete'] = state['updates'] >= plan['parameter_updates'] and state['elapsed'] >= wall_target
        if state['updates'] >= plan['max_updates'] and not state['complete']:
            raise RuntimeError('Update safety ceiling reached before comparison budgets')
        # Never delete selected or current state. Private files here were all
        # created by this trajectory, not pre-existing user checkpoints.
        for old in (folder / 'native').glob('checkpoint-*.pt'):
            if old != result.checkpoint:
                old.unlink()
        selected_paths = {v['export'] for v in state['best'].values()}
        for old in folder.glob('selected-*'):
            if str(old) not in selected_paths:
                shutil.rmtree(old)
        artifacts.write_json(folder / 'state.json', state)
        print(f'PROGRESS {name} update={state["updates"]} seconds={state["elapsed"]:.2f} validation={score:.6f}', flush=True)
        if state['complete'] or state['updates'] == plan['validation_every'] or state['updates'] % plan['persist_every'] == 0:
            publish_boundary(folder, persistent, state)
            last_durable = state['updates']
        # Native train installs/restores its signal handler at optimizer boundaries.
        if result.state.update_step < step:
            if state['updates'] > last_durable:
                publish_boundary(folder, persistent, state)
            raise InterruptedError('Stopped on a native optimizer boundary')
    del result, model
    gc.collect()
    torch.cuda.empty_cache()
    return state


def evaluate_trajectory(state, entry, source, plan, output, drive):
    from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast
    _, _, data = load(source / 'data')
    for budget, selected in state['best'].items():
        path = output / f'seed-{state["seed"]}-{state["retrieval"]}-{budget}.json'
        if path.exists():
            if read(path)['plan'] != identity(plan):
                raise ValueError('Existing report belongs to another comparison plan')
            publish_file(path, drive / 'reports' / path.name)
            continue
        model = AutoModelForCausalLM.from_pretrained(selected['export'], local_files_only=True,
                                                    trust_remote_code=False).to('cuda')
        model.config.use_cache = False
        tok = PreTrainedTokenizerFast.from_pretrained(selected['export'], local_files_only=True)
        # Checkpoints selected exclusively on validation; test is visited only
        # after every planned training trajectory has reached its fixed budgets.
        report = baseline.evaluate(model, tok, data, 'test', retrieval=state['retrieval'], seed=state['seed'])
        profiled = baseline.evaluate(model, tok, data, 'test', retrieval=state['retrieval'],
                                     seed=state['seed'], profile_flops=True)
        if report['observations'] != profiled['observations']:
            raise ValueError('FLOPs instrumentation changed baseline predictions')
        eligible = [h for h in state['history'] if h['update'] <= plan['parameter_updates']] if budget == 'parameter' else [
            h for h in state['history'] if h['elapsed'] <= entry['execution_seconds']]
        endpoint = eligible[-1]
        report.update(budget=budget, data=entry['data_identity'], plan=identity(plan),
                      model_sha256=selected['model_sha256'], model_artifact=selected['artifact'], selected=selected,
                      cost=dict(updates=endpoint['update'], execution_seconds=endpoint['elapsed'],
                                target_execution_seconds=entry['execution_seconds'] if budget == 'wall' else None,
                                training_flops=state['flops']['training_flops_per_update'] * endpoint['update'],
                                validation_flops=state['validation_flops_per_check'] * len(eligible),
                                methodology=costs.METHODOLOGY, peak_memory_bytes=state['peak_memory_bytes'],
                                inference_flops={name: value['dense_attention_flops'] for name, value in profiled['variants'].items()},
                                inference_seconds=report['wall_seconds'], inference_batch=32,
                                trajectory_publication_seconds=state.get('publication_seconds', 0.),
                                trajectory_export_seconds=state.get('export_seconds', 0.),
                                parameters=report['parameters'], parameter_target=plan['parameter_target'],
                                parameter_relative_difference=report['parameters'] / plan['parameter_target'] - 1,
                                hardware=plan['hardware'], total_trajectory_execution_seconds=state['elapsed'],
                                clock_scope='native train including optimizer restore/checkpoint plus validation; excludes selected export, Drive transfers and test evaluation',
                                qualification='Historical M1 segment clock excludes trainer construction; baseline includes optimizer restore. Read actual budget shortfall and separate overhead, not an exact-work claim.'))
        artifacts.write_json(path, report)
        publish_file(path, drive / 'reports' / path.name)
        print(f'REPORT {path}', flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--preflight', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--drive', type=Path, required=True)
    parser.add_argument('--deadline', type=float, required=True)
    args = parser.parse_args()
    if digest(args.plan) != args.plan_sha256:
        raise ValueError('Plan file does not match its published hash')
    plan = read(args.plan)
    check_environment(plan)
    check_source(plan)
    verify(args.preflight, digest(args.preflight))
    pilot = read(args.preflight)
    if (pilot.get('status') != 'cuda_drive_resume_verified' or pilot.get('plan') != identity(plan)
            or pilot.get('determinism') != dict(enabled=True, warn_only=False)
            or pilot.get('gpu') != plan['hardware']['gpu'] or pilot.get('torch') != plan['hardware']['torch']):
        raise ValueError('Verified CUDA/Drive preflight for this plan is required')
    if not time.time() + 180 < args.deadline <= time.time() + plan['session_hours'] * 3600:
        raise ValueError('Deadline must be within the fixed allocation budget with time to publish safely')
    args.root.mkdir(parents=True, exist_ok=True)
    args.drive.mkdir(parents=True, exist_ok=True)
    sources = {entry['seed']: source_run(args.root, entry) for entry in plan['runs']}
    states = []
    # Training first: no new baseline test outcomes can affect remaining runs.
    for entry in plan['runs']:
        for retrieval in (True, False):
            state = run_trajectory(plan, entry, sources[entry['seed']], args.root, args.drive, retrieval, args.deadline)
            states.append((entry, state))
    output = args.root / 'reports'
    output.mkdir(exist_ok=True)
    for entry, state in states:
        if time.time() + 180 >= args.deadline:
            raise TimeoutError('Training is durable; evaluation must resume within a new allocation')
        evaluate_trajectory(state, entry, sources[entry['seed']], plan, output, args.drive)
    for entry in plan['runs']:
        path = output / f'modular-cost-seed-{entry["seed"]}.json'
        if path.exists():
            if read(path)['plan'] != identity(plan):
                raise ValueError('Existing cost report belongs to another comparison plan')
            publish_file(path, args.drive / 'reports' / path.name)
            continue
        if time.time() + 600 >= args.deadline:
            raise TimeoutError('Training/reports are durable; cost profiling must resume later')
        source = sources[entry['seed']]
        system, _, _, _, _ = artifacts.checkpoint_system(source / 'checkpoint/boundary-11-00000')
        report = costs.cognition_training_estimate(system, load(source / 'data')[2],
                                                   samples_per_stage=plan['flops_samples_per_stage'])
        reference_path = Path(__file__).resolve().parents[1] / entry['report']
        if digest(reference_path) != entry['report_sha256']:
            raise ValueError('Original immutable report hash differs')
        reference_report = read(reference_path)
        report['inference'] = costs.cognition_inference_estimate(
            system, load(source / 'data')[2], reference_report, sample_worlds=plan['flops_inference_worlds'])
        report.update(data=entry['data_identity'], hardware=plan['hardware'],
                      execution_seconds=entry['execution_seconds'], original_counters=entry['counters'],
                      checkpoint_id=entry['checkpoint_id'], plan=identity(plan))
        artifacts.write_json(path, report)
        publish_file(path, args.drive / 'reports' / path.name)
        del system
        gc.collect()
        torch.cuda.empty_cache()
    artifacts.write_json(args.root / 'complete.json', dict(status='reports_complete', plan=identity(plan),
                                                          reports={path.name: digest(path) for path in sorted(output.glob('*.json'))}))
    publish_file(args.root / 'complete.json', args.drive / 'complete.json')
    print('COMPLETE reports verified on Drive', flush=True)


if __name__ == '__main__':
    main()
