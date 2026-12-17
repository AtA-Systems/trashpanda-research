"""14F v2 CPU-only reservation audit. No checkpoints, scoring or panel files.

Use the approved opaque ID set and the existing non-test bundle. Do not call
legacy reservation, preparation or scoring functions to recreate either input.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import random
import sys

from scripts import d13_data, e14_data, e14_lock, e14_stream, e14f_design, query_data, role_data
from trashpanda.cognition import tasks
from trashpanda.provenance.core import canonical_bytes

PLAN = 'e8ef36783407c849570fe17a96ab997282a87273ad646b58c924fe8aec237ea3'
EXPORT = '8ca2f2f42186eeb7a654192d5d60c13210216efc8e8ac46661a867c91b6da032'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(obj):
    return sha256(canonical_bytes(obj)).hexdigest()


def inventory(ids):
    return dict(count=len(ids), sha256=digest(sorted(ids)))


def export_ids(raw):
    require(sha256(raw).hexdigest() == EXPORT, 'Unverified custody export')
    values = json.loads(raw)
    require(len(values) == 3072 and values == sorted(set(values)), 'Invalid export inventory')
    return set(values)


def ledger(pools, legacy):
    """Verify each block before merging; training-only exposure remains separate."""
    test_ids = export_ids(legacy.read_bytes())
    require(sha256(pools.read_bytes()).hexdigest() == e14_lock.POOLS, 'Non-test archive drift')
    raw = e14_stream.SUPPORT.read_bytes()
    require(sha256(raw).hexdigest() == e14_lock.SUPPORT, 'Support commitment drift')
    ref = json.loads(raw)
    # This stops at 13D. No e14_data.reserve, e14_stream.prepare or e14_scoring.prepare.
    scored, trained, previous = e14_data.history()
    hist = {k: inventory(v) for k, v in [('scored', scored), ('trained', trained), ('d13', previous)]}
    require(hist == ref['history'], 'Historical inventory drift')
    prior = scored | previous
    groups = e14_stream.load(pools)
    reserved = test_ids.copy()
    for split, rows in groups.items():
        for task, examples in rows.items():
            require(len(examples) == ref['pools'][split][task]['accepted'], 'Wrong pool size')
            for a, b, *edits in examples:
                require(len(edits) == (2 if split == 'validation' else 0), 'Wrong non-test arity')
                base = query_data.fact_id(a)
                require(base == query_data.fact_id(b), 'A/B identity mismatch')
                reserved.add(base)
                reserved.update(map(query_data.fact_id, edits))
    del groups
    require(len(reserved) == ref['distinct_facts'] == 89728 and prior.isdisjoint(reserved),
            'Duplicate or overlapping 14A reservations')
    denied = prior | reserved
    support = e14_data.finite_support(denied, trained, set())
    counts = {g: {k: support[g][k] for k in ('available', 'unseen')} for g in ('one', 'variables')}
    require(counts == {'one': dict(available=1838, unseen=19), 'variables': dict(available=7911, unseen=967)},
            'Finite support differs from v2 inventory')
    return denied, trained, dict(history=hist, reservation_14a=inventory(reserved), denied=inventory(denied),
                                 export=inventory(test_ids), support=counts, pools_sha256=e14_lock.POOLS,
                                 support_sha256=e14_lock.SUPPORT)


def draw(task, rng, denied, trained, used, target, limit):
    """Consume exactly one complete proposal even for an ineligible base."""
    rows = []
    for attempt in range(1, limit+1):
        pair = role_data.sample(rng, task, True)
        cases = pair if task == 'one' else role_data.intervene(rng, pair)
        ids = tuple(query_data.fact_id(row) for row in (cases[0], *cases[2:]))
        require(len(set(ids)) == len(ids), 'Proposal repeats an identity')
        protected = e14_data.protected_roles('test', task, False)
        if not (denied.isdisjoint(ids) and used.isdisjoint(ids) and trained.isdisjoint(ids[:protected])):
            continue
        used.update(ids)
        rows.append(cases)
        if len(rows) == target:
            return rows, attempt
    raise ValueError(f'BLOCKED: {task} accepted {len(rows)}/{target} in {limit} attempts')


def tokens(rows):
    result = {}
    for lang in ('en', 'es'):
        tok = d13_data.tokenizer(lang)
        texts = [tasks.render(row, lang, 0) for row in rows]
        require(all(tasks.parse(t, lang) == row for t, row in zip(texts, rows, strict=True)),
                'Template 0 round-trip failure')
        inputs = tok.batch(texts)
        targets = tok.batch([d13_data.answer(tasks.execute(row)[0], lang) for row in rows])
        require(inputs.size(1) <= 32 and targets.size(1) <= 8 and
                not (inputs == tok.UNK).any() and not (targets == tok.UNK).any(), 'Token coverage failure')
        result[lang] = dict(max_input=inputs.size(1), max_target=targets.size(1), tokenizer=tok.identity)
    return result


def reserve(plan, denied, trained):
    from scripts import e14f_check
    panel = plan['panel']
    used, checked, report = set(), set(), {}
    for task in panel['task_order']:
        rng = random.Random(f"14F:{plan['test_seed']}:{task}")
        rows, attempts = draw(task, rng, denied, trained, used, plan['worlds_per_task'],
                              panel['attempts_per_task'])
        flags, commitment = [], sha256()
        for cases in rows:
            require(len(cases) == panel['questions_per_world'][task], 'Question count drift')
            ids, exposed = e14f_check.check(task, cases, denied, trained, checked)
            require(ids == tuple(query_data.fact_id(row) for row in (cases[0], *cases[2:])) and
                    tuple(exposed) == tuple(i in trained for i in ids), 'Independent checker mismatch')
            checked.update(ids)
            flags.append(list(exposed))
            commitment.update(canonical_bytes(cases) + b'\n')
        require(checked == used, 'Cross-task inventory mismatch')
        roles = ['base'] if task == 'one' else ['base', 'relevant', 'irrelevant']
        entry = dict(accepted=len(rows), attempts=attempts, sha256=commitment.hexdigest(),
                     exposure_sha256=digest(flags), exposed=dict(zip(roles, map(sum, zip(*flags)), strict=True)),
                     tokens=tokens([q for cases in rows for q in cases]))
        if task == 'variables':
            names = ('neither', 'relevant_only', 'irrelevant_only', 'both')
            strata = dict.fromkeys(names, 0)
            for _, r, i in flags:
                strata[names[int(r)+2*int(i)]] += 1
            entry['edit_exposure'] = strata
        report[task] = entry
    require(len(used) == 2560 and denied.isdisjoint(used), 'Invalid final fact inventory')
    return dict(tasks=report, facts=inventory(used), historical_collisions=len(denied & used))


def audit(pools, legacy, ledger_out=None):
    require(sys.implementation.name == 'cpython' and platform.python_version() == '3.13.18',
            'Use CPython 3.13.18 for the v2 reservation')
    plan = e14f_design.design()
    require(e14_lock.digest(plan) == PLAN, 'Design drift')
    denied, trained, metadata = ledger(pools, legacy)
    if ledger_out is not None:
        # These sets can be enumerated over small domains. Never publish or ship to a worker.
        with ledger_out.open('xb') as out:
            out.write(canonical_bytes(dict(denied=sorted(denied), training_exposure=sorted(trained))))
    result = reserve(plan, denied, trained)
    return dict(study='14F', design_sha256=PLAN, python=platform.python_version(), software=plan['software'],
                inventory=metadata, reservation=result, commitment=digest(result), feasible=True)


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pools', type=Path, required=True)
    parser.add_argument('--legacy-ids', type=Path, required=True)
    parser.add_argument('--private-ledger-out', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.pools, args.legacy_ids, args.private_ledger_out), indent=2, sort_keys=True))
