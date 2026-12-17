"""14F v2: append-only receipt checks, fit seal, one-shot claims and offline reduction.

No panel or checkpoint reads. External pins are trust inputs, not data recovered
from an untrusted result. Hashes bind evidence; they do not authenticate a writer.
"""
import argparse
import math
import os
from pathlib import Path
import re

from scripts import e14_lock, e14f_audit as audit, e14f_design as design, e14f_panel as panel
from scripts.e14f_identity import SLICE, binding, check_modules, gate, require, same, sha
from scripts.e14_lock import digest
from trashpanda.provenance.core import canonical_bytes, parse_json


def manifest(revision, source_sha, inventory_signoff, authorization, start):
    plan = design.design()
    require(re.fullmatch('[a-f0-9]{40}', revision) and type(start) is int and start > 0 and
            digest(plan) == audit.PLAN, 'Unrecognized source, clock or design')
    panel.proof()
    return dict(schema='14F-v2/evidence-1', study='14F', revision=revision, source_sha=sha(source_sha),
                inventory_signoff=sha(inventory_signoff), authorization=sha(authorization),
                start=start, deadline=start+18000, software=plan['software'], pools=plan['pools'],
                env=e14_lock.ENV, driver='580.82.07', device='Tesla T4', plan_sha=audit.PLAN,
                validation_slice_sha=SLICE, panel=panel.PANEL, report_sha=panel.REPORT_SHA,
                ledger_sha=panel.LEDGER, order=order(plan['jobs']))


def check_manifest(record):
    same(record, manifest(*(record[k] for k in ('revision', 'source_sha', 'inventory_signoff',
                                                'authorization', 'start'))), 'Manifest drift')


def order(jobs):
    return [dict(scope=scope, parent=j['key']) for scope in ('main', 'replacement')
            for j in jobs if j['stage'] == 'S']


def timestamp(t, lower, upper):
    require(type(t) in (int, float) and math.isfinite(t) and lower <= t < upper, 'Invalid time boundary')
    return t


def schedule(plan):
    return [(j, tick) for j in plan['jobs'] for tick in plan['schedules'][j['stage']]['saves']]


def inspect(record, publications):
    """Verify an exact prefix of the serial save ledger; return only completed terminals."""
    from scripts.e14f_fit import validate_history
    check_manifest(record)
    expected = schedule(design.design())
    require(isinstance(publications, list) and len(publications) <= len(expected), 'Publication overflow')
    m, terminals, seen, prior = digest(record), {}, set(), []
    last = record['start']
    for i, pub in enumerate(publications):
        job, step = expected[i]
        require(set(pub) == {'identity', 'sha', 'history', 'modules', 'certificate', 'verified_at'},
                'Malformed publication')
        last = timestamp(pub['verified_at'], last, record['deadline']-1800)
        h = sha(pub['sha'])
        require(h not in seen, 'Duplicate checkpoint')
        seen.add(h)
        parent = terminals.get(job['parent'])
        parent_sha = parent['checkpoint_sha'] if parent else None
        same(pub['identity'], dict(job=job, manifest_sha=m, parent_sha=parent_sha, step=step),
             'Unexpected publication identity')
        history = pub['history']
        validate_history(job, history, step)
        same(history[:len(prior)], prior, 'History rewrite')
        terminal = step == job['end']
        prior = [] if terminal else history
        hashes = pub['modules']
        check_modules(job, hashes)
        if job['stage'] == 'S':
            for k in ('core', 'anchor'):
                same(hashes[k], parent['modules'][k], 'Changed prefix partner')
        if job['stage'] == 'refit':
            anchor = parent['modules']['anchor']
            require(all(row['anchor_sha'] == anchor for row in history), 'Wrong refit Anchor')
        cert = pub['certificate']
        if terminal and job.get('role') == 'encoder':
            fields = binding(job, m, h, parent_sha, anchor, hashes)
            same(cert, dict(**fields, local=cert['local']), 'Rebound certificate')
            gate(cert['local'])  # A valid miss must still proceed to integration.
        else:
            require(cert is None, 'Unexpected certificate')
        if terminal:
            entry = dict(checkpoint_sha=h, parent_sha=parent_sha, modules=hashes,
                         history_sha=digest(history), certificate_sha=digest(cert) if cert else None)
            if job['stage'] == 'refit':
                entry.update(binding(job, m, h, parent_sha, anchor, hashes))
            terminals[job['key']] = entry
    return terminals


def seal(record, publications, drill, sealed_at):
    terminals = inspect(record, publications)
    require(len(terminals) == 30 and len(publications) == 110, 'Unfinished fits')
    first = publications[0]
    same(drill, dict(checkpoint_sha=first['sha'], identity=first['identity'],
                     history_sha=digest(first['history']), restored_at=drill['restored_at']), 'Wrong drill')
    timestamp(drill['restored_at'], first['verified_at'], publications[1]['verified_at'])
    timestamp(sealed_at, publications[-1]['verified_at'], record['deadline']-1800)
    return dict(manifest_sha=digest(record), journal_sha=digest(publications), drill_sha=digest(drill),
                panel=panel.PANEL, sealed_at=sealed_at, terminals=terminals)


def verify_fit(fitted):
    require(set(fitted) == {'manifest', 'publications', 'drill', 'seal'}, 'Missing fit evidence')
    expected = seal(fitted['manifest'], fitted['publications'], fitted['drill'], fitted['seal']['sealed_at'])
    same(fitted['seal'], expected, 'Seal drift')
    return expected


def exclusive(path, payload):
    """Both controller and worker use permanent per-target locks, not per-attempt locks."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'wb') as f:
        f.write(canonical_bytes(payload))
        f.flush()
        os.fsync(f.fileno())
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def target(sealed, job, jobs, scope):
    keys = [job['key']]
    if scope == 'replacement':
        keys += [job['parent']] + [j['key'] for j in jobs if j['parent'] == job['key']]
    else:
        require(scope == 'main', 'Invalid scope')
    return {k: sealed['terminals'][k]['checkpoint_sha'] for k in keys}


def claim_for(fitted, index, previous, at):
    record, sealed = fitted['manifest'], fitted['seal']
    require(type(index) is int and 0 <= index < 10, 'Exhausted claim set')
    route = record['order'][index]
    jobs = design.design()['jobs']
    job = next(j for j in jobs if j['key'] == route['parent'])
    return dict(index=index, **route, claimed_at=at, previous=previous, manifest_sha=digest(record),
                seal_sha=digest(sealed), panel=panel.PANEL, checkpoints=target(sealed, job, jobs, route['scope']))


def lock(folder, claim):
    exclusive(Path(folder)/(claim['scope']+'-'+claim['parent']+'.lock'), claim)


def verify_result(fitted, claim, envelope, certificates):
    sealed = fitted['seal']
    key, scope = claim['parent'], claim['scope']
    entries = sealed['terminals']
    model = entries[key]
    result = envelope['result']
    require(set(result) == {'cells', 'routes', 'calibration', 'partner_hashes', 'after_hashes'},
            'Malformed result')
    hashes = model['modules'].copy()
    refits = {}
    if scope == 'replacement':
        for job in design.design()['jobs']:
            if job['key'] == key:
                prefix = entries[job['parent']]['modules']
                hashes.update(prefix_core=prefix['core'], prefix_anchor=prefix['anchor'],
                              original=prefix['original'])
                hashes['original-tokenizer'] = prefix['original-tokenizer']
            if job['parent'] == key:
                entry = entries[job['key']]
                name = f"{job['role']}-fresh-{job['language']}"
                refits[name] = entry['checkpoint_sha']
                hashes[name], hashes[name+'-tokenizer'] = entry['component_sha'], entry['tokenizer_sha']
                design.check_refit_link(job, entry, dict(**envelope, partner_hashes=result['partner_hashes']),
                                        certificates.get(job['key']))
    same(result['partner_hashes'], hashes, 'Loaded partner mismatch')
    same(result['after_hashes'], hashes, 'Partner changed during score')
    expected = dict(scope=scope, parent=key, parent_sha=model['checkpoint_sha'],
                    panel=panel.PANEL, manifest_sha=sealed['manifest_sha'], seal_sha=digest(sealed),
                    claim_sha=digest(claim), loaded=claim['checkpoints'], refit_checkpoints=refits,
                    result=result, finished_at=envelope['finished_at'])
    same(envelope, expected, 'Stale score or changed checkpoint')


def check_chain(fitted, records):
    sealed = verify_fit(fitted)
    require(isinstance(records, list) and len(records) <= 10, 'Invalid score count')
    certificates = {p['identity']['job']['key']: p['certificate'] for p in fitted['publications']
                    if p['certificate'] is not None}
    scores = {}
    previous, last = digest(sealed), sealed['sealed_at']
    cutoff = fitted['manifest']['deadline']-180
    for i, row in enumerate(records):
        require(set(row) == {'claim', 'output', 'output_sha'}, 'Unresolved claim')
        claim, out = row['claim'], row['output']
        at = timestamp(claim['claimed_at'], last, cutoff)
        same(claim, claim_for(fitted, i, previous, at), 'Claim order or binding mismatch')
        last = timestamp(out['finished_at'], at, cutoff)
        same(row['output_sha'], digest(out), 'Result checksum mismatch')
        verify_result(fitted, claim, out, certificates)
        scores.setdefault(claim['parent'], {})[claim['scope']] = out['result']
        previous = digest(row)
    return scores, certificates, previous, last


def verify(bundle, manifest_pin, evidence_pin):
    from scripts.e14f_decision import reduce
    from scripts.e14f_runner import source_sha
    require(set(bundle) == {'fitted', 'scores'} and digest(bundle) == sha(evidence_pin), 'Evidence drift')
    fitted = bundle['fitted']
    require(digest(fitted['manifest']) == sha(manifest_pin), 'Wrong execution manifest')
    require(fitted['manifest']['source_sha'] == source_sha(), 'Not the frozen verifier source')
    scores, certs, _, _ = check_chain(fitted, bundle['scores'])
    require(len(bundle['scores']) == 10, 'Incomplete scoring')
    return reduce(scores, {k: gate(c['local']) for k, c in certs.items()})


def offline(raw, manifest_pin, evidence_pin):
    try:
        return verify(parse_json(raw), manifest_pin, evidence_pin)
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, ArithmeticError, StopIteration,
            OSError, RecursionError):
        return dict(verdict='invalid/incomplete')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('bundle', type=Path)
    p.add_argument('--manifest-sha', required=True)
    p.add_argument('--evidence-sha', required=True)
    args = p.parse_args()
    result = offline(args.bundle.read_bytes(), args.manifest_sha, args.evidence_sha)
    print(canonical_bytes(result).decode())
    if result['verdict'] == 'invalid/incomplete':
        raise SystemExit(2)
