"""Publish or verify an immutable research checkpoint archive on Google Drive."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil


def digest(path: Path) -> str:
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(json.dumps(value, sort_keys=True) + '\n')
    os.replace(temporary, path)


def publish(source: Path, expected: str, destination: Path) -> dict:
    if digest(source) != expected:
        raise ValueError('Source archive hash mismatch')
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + '.partial')
    shutil.copyfile(source, temporary)
    if digest(temporary) != expected:
        temporary.unlink(missing_ok=True)
        raise ValueError('Drive copy hash mismatch')
    os.replace(temporary, destination)
    # Read the published path, not the temporary handle, before committing the
    # receipt. The next training segment repeats this verification.
    if digest(destination) != expected:
        raise ValueError('Published Drive archive hash mismatch')
    receipt = {'archive': str(destination), 'sha256': expected, 'bytes': destination.stat().st_size}
    atomic_json(destination.with_suffix(destination.suffix + '.receipt.json'), receipt)
    return receipt


def verify(path: Path, expected: str) -> dict:
    receipt_path = path.with_suffix(path.suffix + '.receipt.json')
    receipt = json.loads(receipt_path.read_bytes())
    if receipt != {'archive': str(path), 'sha256': expected, 'bytes': path.stat().st_size}:
        raise ValueError('Drive checkpoint receipt mismatch')
    if digest(path) != expected:
        raise ValueError('Drive checkpoint hash mismatch')
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    put = sub.add_parser('publish')
    put.add_argument('--source', type=Path, required=True)
    put.add_argument('--sha256', required=True)
    put.add_argument('--destination', type=Path, required=True)
    check = sub.add_parser('verify')
    check.add_argument('--path', type=Path, required=True)
    check.add_argument('--sha256', required=True)
    args = parser.parse_args()
    result = publish(args.source, args.sha256, args.destination) if args.command == 'publish' else verify(args.path, args.sha256)
    print('DRIVE ' + json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
