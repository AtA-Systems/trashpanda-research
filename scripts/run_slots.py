"""Offline 12B evaluation; reconstruct the exact inputs even for prediction-only replay."""
import argparse
import json
import platform
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import safetensors
import torch

from trashpanda.cognition.artifacts import write_json
from trashpanda.provenance.core import sha256_bytes
from trashpanda.train import seed_everything
from scripts.fidelity import preflight, worlds
from scripts.run_fidelity import restore, digest
from scripts import slot_probe, slot_stats, slot_worlds

ROOT = worlds.ROOT
PLAN = worlds.REPORTS / 'slot-fidelity/plan.json'


def manifest(rows):
    candidates = json.loads(preflight.CANDIDATE.read_bytes())
    if preflight.manifest(worlds.generate()) != candidates:
        raise ValueError('Parent study identity mismatch')
    inputs = [preflight.CANDIDATE, ROOT / 'docs/experiments/cognition-slot-fidelity.md',
              *(ROOT / f'scripts/{name}.py' for name in ('slot_worlds', 'slot_probe', 'slot_stats', 'run_slots',
                                                         'run_fidelity', 'cognition_colab'))]
    checkpoints = candidates['checkpoints']
    receipt = json.loads((preflight.CANDIDATE.parent / 'complete.json').read_bytes())
    for seed, entry in enumerate(checkpoints):
        p = preflight.CANDIDATE.parent / f'test-{seed}.json'
        if digest(p) != receipt['files'][p.name]:
            raise ValueError('Experiment 12 publication mismatch')
        entry['weights'] = json.loads(p.read_bytes())['weights']
    return dict(schema='cog-exp-012b.v1', rows=len(rows), worlds=len({r['world'] for r in rows}),
                data=sha256_bytes(worlds.payload(rows)), checkpoints=checkpoints,
                files={str(p.relative_to(ROOT)): digest(p) for p in inputs},
                seconds=3600, training_updates=0, device='cpu', threads=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('archives', type=Path, nargs=3)
    args = parser.parse_args()
    start = time.monotonic()
    rows = slot_worlds.generate()
    plan = json.loads(PLAN.read_bytes())
    if manifest(rows) != plan:
        raise ValueError('Frozen inputs differ')
    deadline = start + plan['seconds']
    torch.set_num_threads(plan['threads'])
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    runs = []
    with TemporaryDirectory() as tmp:
        paths = restore(args.archives, Path(tmp), plan['checkpoints'])
        for path, item in zip(paths, plan['checkpoints'], strict=True):
            seed = item['seed']
            seed_everything(seed)
            system = slot_probe.load_cpu(path, item)
            result = slot_probe.measure(system, rows, deadline)
            write_json(out / f'seed-{seed}.json', result)
            runs.append(result)
            print('Finished seed', seed, result['seconds'], flush=True)
    write_json(out / 'summary.json', slot_stats.summarize(rows, runs))
    if time.monotonic() >= deadline:
        raise TimeoutError('No receipt after deadline')
    write_json(out / 'complete.json', dict(source=subprocess.check_output(
        ['git', '-C', ROOT, 'rev-parse', 'HEAD'], text=True).strip(), plan=digest(PLAN),
        files={p.name: digest(p) for p in sorted(out.glob('*.json'))}, seconds=time.monotonic()-start,
        python=platform.python_version(), torch=str(torch.__version__), safetensors=safetensors.__version__))


if __name__ == '__main__':
    main()
