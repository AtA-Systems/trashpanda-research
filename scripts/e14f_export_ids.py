"""Custodian only. Explicit one-time permission required. No ML or task code.

Run with isolated stdlib Python (-I -S). Never invoke during audit or training.
The sole data output is a sorted set of opaque SHA-256 values, without order,
split labels, questions, exposures or scores. Keep it private.
"""
import argparse
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

# Common compressed panel digest committed in all 55 published 14B-D envelopes.
ARCHIVE = 'f0144ed33dcf4ac42343948048f24e998851e2bda7fbe7ce4135ce40690c3819'
SUPPORT = '18bdbf416332b8c40ae35cc5b770c2212d0e4ffb04318559603f4631070ff5f0'


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                      allow_nan=False).encode('utf-8')


def require(valid):
    if not valid:
        raise ValueError('Custody verification failed')


def identity(row):
    family = row['family']
    field = {'graph': 'edges', 'variables': 'instructions'}[family]
    return sha256(encode([family, sorted(row[field])])).hexdigest()


def project(worlds, reference):
    require(set(worlds) == set(reference) == {'one', 'early', 'late', 'variables'})
    ids = set()
    for group, rows in worlds.items():
        require(len(rows) == reference[group]['accepted'] == 256)
        require(sha256(b''.join(encode(r) + b'\n' for r in rows)).hexdigest() == reference[group]['sha256'])
        for a, b, r, i in rows:
            require(identity(a) == identity(b))
            ids.update(map(identity, (a, r, i)))
    require(len(ids) == 3072)
    return encode(sorted(ids))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--authorized-blind-export', action='store_true', required=True)
    p.add_argument('source', type=Path)
    p.add_argument('destination', type=Path)
    args = p.parse_args()
    require(sys.flags.isolated and sys.flags.no_site)
    os.umask(0o077)
    raw = (Path(__file__).resolve().parents[1]/'reports/cognition/e14a/support-v2.1.json').read_bytes()
    require(sha256(raw).hexdigest() == SUPPORT)
    ref = json.loads(raw)['pools']['test']
    # Claim the operation before the sole archive read. Never retry on error.
    with args.destination.with_suffix('.claim').open('xb') as claim:
        claim.write(ARCHIVE.encode())
        claim.flush()
        os.fsync(claim.fileno())
    require(not args.destination.exists())
    compressed = args.source.read_bytes()
    require(sha256(compressed).hexdigest() == ARCHIVE)
    payload = project(json.loads(gzip.decompress(compressed))['worlds'], ref)
    with args.destination.open('xb') as out:
        out.write(payload)
        out.flush()
        os.fsync(out.fileno())
    require(args.destination.read_bytes() == payload)
    print('Verified 4 commitments; 3072 unique IDs; export SHA-256:', sha256(payload).hexdigest())


if __name__ == '__main__':
    try:
        main()
    except Exception:
        raise SystemExit('Export blocked. No automatic retry.') from None
