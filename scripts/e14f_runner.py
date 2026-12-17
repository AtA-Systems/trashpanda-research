"""14F v2 portable worker boundary. No provisioner and no approved execution pin.

The future trusted launcher must supply the independently authorized manifest pin,
never from a worker request. A worker receives exactly one operation per process.
"""
import os
from pathlib import Path
import platform
import subprocess
import time

from scripts import e14f_design as design, e14f_evidence as evidence, e14f_panel as panel
from scripts.e14f_identity import check_slice, modules, require, same
from scripts.e14_lock import digest
from trashpanda.provenance.core import parse_json, sha256_file

APPROVED_MANIFEST_SHA = None
ROOT = Path(__file__).resolve().parents[1]


def source_sha(root=ROOT):
    files = [root/'docs/experiments/cognition-e14f.md', root/'docs/experiments/cognition-e14f-runner.md']
    for folder in ('scripts', 'src/trashpanda'):
        files.extend((root/folder).rglob('*.py'))
    return digest({str(p.relative_to(root)): sha256_file(p) for p in files})


def clock(record, scoring):
    return evidence.timestamp(time.time(), record['start'], record['deadline']-(180 if scoring else 1800))


def approved(record, scoring):
    require(APPROVED_MANIFEST_SHA is not None and digest(record) == APPROVED_MANIFEST_SHA,
            '14F has no matching execution approval')
    evidence.check_manifest(record)
    require(record['source_sha'] == source_sha(), 'Execution source mismatch')
    clock(record, scoring)


def _device(record, scoring):
    approved(record, scoring)
    import torch
    import transformers
    env = [str(torch.__version__), torch.version.cuda, transformers.__version__, platform.python_version()]
    require(env == record['env'] and platform.python_implementation() == 'CPython' and
            torch.get_default_dtype() == torch.float32 and not torch.is_autocast_enabled('cuda') and
            os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8' and
            torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == record['device'],
            'Wrong 14F environment')
    drivers = subprocess.check_output(['nvidia-smi', '--query-gpu=driver_version',
                                       '--format=csv,noheader'], text=True).splitlines()
    require(drivers == [record['driver']], 'Driver mismatch')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32 = False


def next_fit(record, publications):
    completed = evidence.inspect(record, publications)
    steps = evidence.schedule(design.design())
    require(len(publications) < len(steps), 'No unfinished job')
    job, _ = steps[len(publications)]
    parent_sha = completed[job['parent']]['checkpoint_sha'] if job['parent'] else None
    resume = None
    if publications and publications[-1]['identity']['job'] == job:
        latest = publications[-1]
        resume = latest['identity']['step'], latest['sha']
    return job, parent_sha, resume


class _FirstSave(Exception):
    pass


def fit(record, publications, drill, pools_path, root, publish, restored):
    """One job or first-save break. publish must durably verify bytes before returning.

    restored receives the verification receipt on the next, cold process. The
    controller must supply its complete append-only journal, never a stale prefix.
    """
    _device(record, False)
    from scripts import e14_stream, e14f_fit
    job, parent_sha, resume = next_fit(record, publications)
    require(sha256_file(pools_path) == record['pools'], 'Wrong non-test data')
    pools = e14_stream.load(pools_path)
    check_slice(pools)
    if not publications:
        require(drill is None, 'Unexpected drill')
    elif drill is None:
        require(len(publications) == 1 and resume[0] == 250, 'Missing restore drill')
        first = publications[0]
        model, history = e14f_fit.load(job, digest(record), root, 'cuda', None, *resume)
        same(modules(job, model), first['modules'], 'Restored prefix mismatch')
        same(history, first['history'], 'Restore history mismatch')
        del model
        restored(dict(identity=first['identity'], checkpoint_sha=first['sha'],
                      history_sha=digest(history), restored_at=clock(record, False)))
    else:
        first = publications[0]
        same(drill, dict(identity=first['identity'], checkpoint_sha=first['sha'],
                         history_sha=digest(first['history']), restored_at=drill['restored_at']), 'Wrong drill')
        evidence.timestamp(drill['restored_at'], first['verified_at'], clock(record, False))

    def save(path, h, identity, history, hashes, certificate):
        clock(record, False)
        publish(path, dict(identity=identity, sha=h, history=history, modules=hashes, certificate=certificate))
        if job['key'] == '14F-17000-prefix' and identity['step'] == 250:
            raise _FirstSave

    try:
        e14f_fit.run(job, digest(record), pools, root, 'cuda', parent_sha, resume, save,
                     lambda: clock(record, False))
    except _FirstSave:
        return 'cold-restore-required'
    return 'terminal'


def begin_claim(fitted, records, folder):
    """Durable controller-side barrier, before any score dispatch."""
    record = fitted['manifest']
    approved(record, True)
    _, _, previous, last = evidence.check_chain(fitted, records)
    at = clock(record, True)
    require(at >= last, 'Nonmonotonic claim clock')
    claim = evidence.claim_for(fitted, len(records), previous, at)
    evidence.lock(folder, claim)
    return claim


def _terminal(fitted, claim, root, device, read_panel):
    from scripts import e14f_fit, e14f_score
    jobs = {j['key']: j for j in design.design()['jobs']}
    seal, scope = fitted['seal'], claim['scope']
    loaded, refits, parts = {}, {}, {}
    model = prefix = None
    for key, checkpoint in claim['checkpoints'].items():
        job, entry = jobs[key], seal['terminals'][key]
        obj, history = e14f_fit.load(job, seal['manifest_sha'], root, device, entry['parent_sha'],
                                     job['end'], checkpoint)
        require(digest(history) == entry['history_sha'], 'Wrong terminal history')
        same(modules(job, obj), entry['modules'], 'Sealed module mismatch')
        loaded[key] = checkpoint  # load verified actual file bytes, not just its name
        if job['stage'] == 'S':
            model = obj
        elif job['stage'] == 'prefix':
            prefix = obj
        else:
            parts[job['role'], job['language']] = obj
            refits[f"{job['role']}-fresh-{job['language']}"] = checkpoint
    groups = panel.check(parse_json(read_panel()))
    result = e14f_score.score(scope, model, prefix, parts, groups)
    return dict(scope=scope, parent=claim['parent'], parent_sha=loaded[claim['parent']],
                loaded=loaded, refit_checkpoints=refits, manifest_sha=seal['manifest_sha'],
                seal_sha=digest(seal), panel=panel.PANEL, claim_sha=digest(claim), result=result)


def score(fitted, records, claim, root, panel_path):
    """Worker-side second barrier. A failure at any point burns the external claim."""
    record = fitted['manifest']
    _device(record, True)
    from torch.nn.attention import SDPBackend, sdpa_kernel
    _, certificates, previous, last = evidence.check_chain(fitted, records)
    at = evidence.timestamp(claim['claimed_at'], last, record['deadline']-180)
    same(claim, evidence.claim_for(fitted, len(records), previous, at), 'Ineligible score request')
    evidence.lock(root/'claimed', claim)

    def read_panel():
        clock(record, True)
        return panel_path.read_bytes()

    with sdpa_kernel(SDPBackend.MATH):
        out = _terminal(fitted, claim, root, 'cuda', read_panel)
    out['finished_at'] = clock(record, True)
    require(out['finished_at'] >= at, 'Claim clock mismatch')
    evidence.verify_result(fitted, claim, out, certificates)
    row = dict(claim=claim, output=out, output_sha=digest(out))
    evidence.exclusive(root/'scores'/(digest(claim)+'.json'), row)
    return row
