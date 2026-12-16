"""Join locked C/S scores to the 17 additional paths. Never run inference."""
import re
from statistics import mean

from scripts import d13_data, e14_decision as pc, e14_lock as lock, e14_mod, e14_swap


def _integrity(result):
    if result['routes'] != e14_swap._routes():
        raise ValueError('Changed replacement routing')
    hashes = result['partner_hashes']
    parts = {'original': e14_mod._reference_vocab().identity}
    for role, lang in e14_swap._ROLES:
        for version in ('fresh', 'incumbent'):
            parts[f'{role}-{version}-{lang}'] = d13_data.tokenizer(lang).identity
    expected = {f'{k}-tokenizer': v for k, v in parts.items()}
    pc._keys(hashes, set(expected) | set(parts) | {'core', 'anchor', 'prefix_core', 'prefix_anchor'})
    if (any(not re.fullmatch('[0-9a-f]{64}', v) for v in hashes.values()) or
            any(hashes[k] != v for k, v in expected.items()) or
            any(hashes[k] != hashes['prefix_' + k] for k in ('core', 'anchor'))):
        raise ValueError('Partner or vocabulary drift')
    calibration = result['calibration']
    pc._keys(calibration, [k.removeprefix('decoder-') for k in parts if not k.startswith('encoder-')])
    for c in calibration.values():
        masks = []
        for count, key in [('correct', 'bits'), ('form', 'form_bits'), ('exhausted', 'exhausted_bits')]:
            if not re.fullmatch('[0-9a-f]{4}', c[key]) or int(c[key], 16).bit_count() != c[count]:
                raise ValueError('Invalid calibration mask')
            masks.append(int(c[key], 16))
        if masks[2] & (masks[0] | masks[1]):
            raise ValueError('Exhausted calibration')


def _transition(before, after):
    kept = (before & after).bit_count()
    broken = before.bit_count() - kept
    return dict(retained=kept, broken=broken, fixed=after.bit_count()-kept,
                still_wrong=pc.W-(before | after).bit_count(), broken_pct=100*broken/pc.W,
                conditional_pct=100*broken/before.bit_count() if before else None)


def analyze(record, main, swaps):
    """Input mappings hold unmodified e14_terminal output envelopes by trial key."""
    lock.check_seal(record)
    if not record['include_d']:
        raise ValueError('D not sealed')
    jobs = [t for t in lock.jobs() if t['arm'] != 'prefix']
    parents = [t['key'] for t in jobs if t['endpoint'] == 'C' and t['arm'] == 'S']
    digest = lock.digest(record)
    panel = None
    for scope, rows, keys in [('main', main, [t['key'] for t in jobs]), ('replacement', swaps, parents)]:
        pc._keys(rows, keys)
        for key, row in rows.items():
            if panel is None:
                panel = row["panel"]
            if (not re.fullmatch('[a-f0-9]{64}', panel) or row['panel'] != panel or row['scope'] != scope
                    or row['key'] != key or row['seal'] != digest):
                raise ValueError('Score identity drift')
    gates, failures = [], []
    routes = e14_swap._routes()
    systems = {}
    for key in parents:
        incumbent = main[key]['result']['cells']
        result = swaps[key]['result']
        _integrity(result)
        pc._keys(incumbent, pc.TASKS)
        pc._keys(result['cells'], pc.TASKS)
        for name, cal in result['calibration'].items():
            if name != 'original' and cal['correct'] != 16:
                target = gates if name.startswith('incumbent') else failures
                target.append([key, name, 'calibration'])
        systems[key] = {}
        for task in pc.TASKS:
            extra = result['cells'][task]
            pc._keys(incumbent[task], pc.ROUTES)
            pc._keys(extra, routes)
            cells = {**incumbent[task], **extra}
            paired = {name: pc._cell(cell)['paired'] for name, cell in cells.items()}
            paths = systems[key][task] = {}
            for name, cell in cells.items():
                summary = paths[name] = {f: cell[f] for f in pc.FIELDS}
                if name.startswith(('encoder-', 'decoder-')):
                    before = paired[name.split('-', 1)[1]]
                    change = summary['transition'] = _transition(before, paired[name])
                    if change['broken_pct'] > 5:
                        failures.append([key, task, name, 'individual broken'])
    averages = {}
    for task in pc.TASKS:
        paths = averages[task] = {}
        for name in (*pc.ROUTES, *routes):
            rows = [s[task][name] for s in systems.values()]
            rates = paths[name] = {f: mean(r[f] for r in rows)*100/(pc.W*(4 if f in ('form','exhausted') else 1))
                                   for f in pc.FIELDS}
            if 'transition' in rows[0]:
                rates['broken_pct'] = mean(r['transition']['broken_pct'] for r in rows)
                if rates['broken_pct'] > 2:
                    failures.append([task, name, 'mean broken'])
        baseline = paths['structured-original']['paired']
        if baseline < 97:
            gates.append([task, 'structured'])
        for name, rates in paths.items():
            if name not in pc.ROUTES and 'broken_pct' not in rates:
                continue
            target = gates if name in pc.ROUTES else failures
            if baseline - rates['paired'] > 5:
                target.append([task, name, 'structured loss'])
            if rates['form'] < 99:
                target.append([task, name, 'form'])
        for direction in pc.ROUTES:
            src, dst = direction.split('-')
            if src != dst and paths[src+'-'+src]['paired'] - paths[direction]['paired'] > 2:
                gates.append([task, direction, 'cross-language'])
    return dict(decision='inconclusive' if gates else 'fail' if failures else 'pass',
                incumbent_failures=gates, swap_failures=failures, systems=systems,
                worlds_per_task=pc.W, mean_percent=averages, seal=digest, panel=panel)
