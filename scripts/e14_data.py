"""14A CPU-only reservation dry run. Emit counts and hashes, never a panel."""
import argparse
from functools import cache
from hashlib import sha256
from itertools import combinations, permutations
import json
from math import perm
import random
from unittest.mock import patch

from trashpanda.cognition import tasks
from trashpanda.provenance.core import canonical_bytes
from scripts import d13_data, query_data, role_data
from scripts.query_data import fact_id

SEEDS = {'test': 14100, 'validation': 14101, 'train': 14102}
TRAIN = {'one': 512, 'early': 20000, 'late': 20000, 'variables': 2048}
COUNTS = {'test': dict.fromkeys(TRAIN, 256), 'validation': dict.fromkeys(TRAIN, 128),
          'en': TRAIN, 'es': TRAIN}


def history():
    # Replay the historical generators, not saved panels or predictions. 13D
    # is the last study at c526aa3; include even its language-pool edits.
    # Nested historical generators repeatedly rebuild the same M1/12 ledger.
    # Some mutate their copy. Scope this optimization to single-process replay.
    ledger = cache(query_data.history)
    with patch.object(query_data, 'history', lambda: ledger().copy()):
        scored, trained = d13_data.history()
        previous = {fact_id(t) for groups in d13_data.generate().values()
                    for rows in groups.values() for a, _, r, i in rows for t in (a, r, i)}
    if len(previous) != 3 * len(TRAIN) * sum(d13_data.COUNTS.values()) or previous & scored:
        raise ValueError('Unexpected 13D inventory')
    return scored, trained, previous


def finite_support(scored, trained, previous):
    one = {fact_id(dict(family='graph', edges=[[root, x, a], [root, y, b]]))
           for root, a, b in permutations(tasks.ENTITIES, 3)
           for x, y in combinations(tasks.LABELS, 2)}
    lookup = {fact_id(dict(family='variables', instructions=[
        ['set', k, v] for k, v in zip(keys, values, strict=True)]))
        for keys in combinations(tasks.ENTITIES, 3) for values in permutations(tasks.VALUES, 3)}
    result = {}
    for group, ids in [('one', one), ('variables', lookup)]:
        available = ids - scored - previous
        unseen = available - trained
        result[group] = dict(total=len(ids), scored=len(ids & scored), d13=len(ids & previous),
                             available=len(available), unseen=len(unseen),
                             eligible_before_edits=len(available if group == 'one' else unseen))
    # Early/late share one fact space: choose root-label pair from four,
    # then assign seven distinct entities in canonical label order.
    residues = [sum(labels) % 4 for labels in combinations(range(len(tasks.LABELS)), 4)]
    scale = 6 * perm(len(tasks.ENTITIES), 7)
    result['shared_branching_before_exclusions'] = dict(
        test=residues.count(0) * scale, other=(len(residues) - residues.count(0)) * scale)
    return result


def protected_roles(split, group, strict_lookup):
    """Number of leading identities (base, relevant, irrelevant) requiring novelty."""
    if split in ('en', 'es') or group == 'one':
        return 0
    return 1 if group == 'variables' and not strict_lookup else 3


def check(cases, split, group, blocked, trained, *, strict_lookup=False):
    """Validate a proposed reservation independently of rejection sampling."""
    held = split in ('test', 'validation')
    if len(cases) != (4 if held else 2):
        raise ValueError('Wrong edit count')
    a, b, *edits = cases
    ids = tuple(map(fact_id, (a, *edits)))
    if fact_id(b) != ids[0] or len(set(ids)) != len(ids) or not blocked.isdisjoint(ids):
        raise ValueError('Fact collision or changed base')
    if not trained.isdisjoint(ids[:protected_roles(split, group, strict_lookup)]):
        raise ValueError('Historical training overlap')
    key = 'instructions' if group == 'variables' else 'edges'
    if any(dict(t, **{key: a[key]}) != a for t in edits):
        raise ValueError('Edit changed question')
    if group != 'variables':
        diff = [j for j, (x, y) in enumerate(zip(a['labels'], b['labels'], strict=True)) if x != y]
        if a['start'] != b['start'] or diff != [int(group == 'late')]:
            raise ValueError('Wrong branch')
        if group != 'one':
            for t in (a, *edits):
                labels = {row[1] for row in t[key]}
                residue = sum(map(tasks.LABELS.index, labels)) % 4
                if len(labels) != 4 or (residue == 0) != (split == 'test'):
                    raise ValueError('Wrong label residue')
    x, y, *changed = [tasks.execute(t)[0] for t in cases]
    if x == y or (held and changed != [y, x]):
        raise ValueError('Invalid intervention or query pair')
    return ids


def reserve(blocked, trained, counts=COUNTS, limit=100_000, *, strict_lookup=False,
            observer=None, test_collector=None):
    used = set(blocked)
    streams = {name: random.Random(seed) for name, seed in SEEDS.items()}
    report = {}
    feasible = True
    for split, groups in counts.items():
        held = split in ('test', 'validation')
        rng = streams[split if held else 'train']
        report[split] = {}
        for group, target in groups.items():
            protected = protected_roles(split, group, strict_lookup)
            strata = dict.fromkeys(('neither', 'relevant_only', 'irrelevant_only', 'both'), 0)
            digest = sha256()
            roles = ('base', 'relevant', 'irrelevant') if held else ('base',)
            exposed = dict.fromkeys(roles, 0)
            accepted = attempts = 0
            while accepted < target and attempts < limit:
                attempts += 1
                pair = role_data.sample(rng, group, split == 'test')
                base = fact_id(pair[0])
                if base in used or (protected and base in trained):
                    continue
                cases = role_data.intervene(rng, pair) if held else pair
                edits = [fact_id(t) for t in cases[2:]]
                if not used.isdisjoint(edits) or (protected == 3 and not trained.isdisjoint(edits)):
                    continue
                ids = check(cases, split, group, used, trained, strict_lookup=strict_lookup)
                if held and group == 'variables':
                    index = int(ids[1] in trained) + 2 * int(ids[2] in trained)
                    strata[tuple(strata)[index]] += 1
                used.update(ids)
                for role, identity in zip(roles, ids, strict=True):
                    exposed[role] += identity in trained
                digest.update(canonical_bytes(cases) + b'\n')
                if observer is not None and split in ('en', 'es', 'validation'):
                    observer(split, group, cases)
                # Terminal scoring only; never forward test rows to the stream observer.
                if test_collector is not None and split == 'test':
                    test_collector(group, cases, tuple(identity in trained for identity in ids))
                accepted += 1
            report[split][group] = dict(target=target, accepted=accepted, attempts=attempts,
                sha256=digest.hexdigest(), exposed=exposed,
                unexposed={role: accepted - n for role, n in exposed.items()})
            if held and group == 'variables' and not strict_lookup:
                report[split][group]['edit_exposure'] = strata
            # Continue diagnostics only: a partial pool never passes the audit.
            feasible &= accepted == target
    return dict(feasible=feasible, pools=report, distinct_facts=len(used) - len(blocked))


def packing_size(triples):
    """Exact maximum disjoint triples, branching on a most contested fact."""
    @cache
    def solve(remaining):
        if not remaining:
            return 0
        incident = {}
        for triple in remaining:
            for fact in triple:
                incident.setdefault(fact, set()).add(triple)
        choices = max(incident.values(), key=len)
        if len(choices) == 1:
            return len(remaining)
        best = solve(remaining - choices)
        for triple in choices:
            conflicts = set().union(*(incident[fact] for fact in triple))
            best = max(best, 1 + solve(remaining - conflicts))
        return best

    return solve(frozenset(triples))


def lookup_capacity(excluded):
    # All edits preserve the key triple. Enumerate the six ordered questions
    # and every permitted unused replacement, then solve each key set exactly.
    total = candidates = 0
    for keys in combinations(tasks.ENTITIES, 3):
        available = {values for values in permutations(tasks.VALUES, 3)
                     if fact_id(dict(family='variables', instructions=[
                         ['set', k, v] for k, v in zip(keys, values, strict=True)])) not in excluded}
        triples = set()
        for base in available:
            for a, b in permutations(range(3), 2):
                swap = list(base)
                swap[a], swap[b] = swap[b], swap[a]
                if tuple(swap) not in available:
                    continue
                for value in tasks.VALUES:
                    if value not in base:
                        edit = base[:b] + (value,) + base[b+1:]
                        if edit in available:
                            triples.add(tuple(sorted((base, tuple(swap), edit))))
        candidates += len(triples)
        total += packing_size(sorted(triples))
    return dict(candidate_triples=candidates, maximum_disjoint=total,
                required=COUNTS['test']['variables'] + COUNTS['validation']['variables'])


def audit(*, strict_lookup=False):
    scored, trained, previous = history()
    support = finite_support(scored, trained, previous)
    if support['one']['available'] != 4014:
        raise ValueError('Historical one-hop inventory drift')
    blocked = scored | previous
    if strict_lookup:
        support['lookup_quartets'] = lookup_capacity(blocked | trained)
    else:
        support['lookup_policy'] = 'v2.1: unseen bases; pre-13D training-only overlap on edits'
    report = reserve(blocked, trained, strict_lookup=strict_lookup)
    if report != reserve(blocked, trained, strict_lookup=strict_lookup):
        raise ValueError('Reservation replay mismatch')
    return dict(report, seeds=SEEDS, support=support, replay=True,
                history={name: dict(count=len(ids), sha256=sha256(canonical_bytes(sorted(ids))).hexdigest())
                         for name, ids in [('scored', scored), ('trained', trained), ('d13', previous)]})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strict-lookup', action='store_true', help='Replay original infeasible v2')
    result = audit(strict_lookup=parser.parse_args().strict_lookup)
    print(json.dumps(result, sort_keys=True, indent=2))
    raise SystemExit(0 if result['feasible'] else 1)
