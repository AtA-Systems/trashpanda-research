"""Rebuild the proposed split and optionally verify local M1 bundles, without inference."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess

from trashpanda.provenance.core import verify_bundle
from . import worlds

CANDIDATE = worlds.REPORTS / 'interface-fidelity/candidate.json'


def manifest(splits):
    root = worlds.ROOT
    upstream = root / 'upstream'
    sha = subprocess.check_output(['git', '-C', upstream, 'rev-parse', 'HEAD'], text=True).strip()
    if (root / 'src').resolve() != (upstream / 'src').resolve() or subprocess.check_output(
            ['git', '-C', upstream, 'status', '--porcelain', '--', 'src']):
        raise ValueError('Expected unmodified pinned source')
    runs = json.loads((worlds.REPORTS / 'milestone-1/summary.json').read_bytes())['runs']
    inputs = [worlds.REPORTS / 'colab-plan.json', worlds.REPORTS / 'milestone-1/summary.json',
              root / 'docs/experiments/cognition-interface-fidelity.md',
              *sorted((root / 'scripts/fidelity').glob('*.py'))]
    return dict(schema='cog-exp-012.candidate.v1', status='review_only', upstream=sha,
                generation_seed=worlds.SEED,
                inputs={str(p.relative_to(root)): sha256(p.read_bytes()).hexdigest() for p in inputs},
                checkpoints=[{k: run[k] for k in ('seed', 'checkpoint_id', 'checkpoint_sha256')}
                             for run in runs],
                splits={name: dict(sha256=sha256(worlds.payload(rows)).hexdigest(),
                                   worlds=len({r['world'] for r in rows}), rows=len(rows),
                                   counts=dict(Counter(':'.join(map(str, worlds.cell(r))) for r in rows)))
                        for name, rows in splits.items()})


def verify_checkpoints(paths, expected):
    if len(paths) != 3 or [item['seed'] for item in expected] != [0, 1, 2]:
        raise ValueError('Require all three checkpoints in seed order')
    for path, item in zip(paths, expected, strict=True):
        result = verify_bundle(path)
        if (not result.ok or result.completeness['status'] == 'incomplete' or
                result.artifact_id != item['checkpoint_id']):
            raise ValueError(f"Checkpoint mismatch for seed {item['seed']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints', type=Path, nargs=3, metavar=('SEED0', 'SEED1', 'SEED2'))
    args = parser.parse_args()
    actual = manifest(worlds.generate())
    if actual != json.loads(CANDIDATE.read_bytes()):
        raise ValueError('Source, protocol, inputs or split differs from candidate')
    print('Candidate and split identities verified; no model evaluation.')
    if args.checkpoints:
        verify_checkpoints(args.checkpoints, actual['checkpoints'])
        print('All three checkpoint bundles verified.')
    else:
        print('Checkpoint availability NOT verified.')


if __name__ == '__main__':
    main()
