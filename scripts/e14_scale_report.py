"""Offline 14A-P2 accounting. No models, allocations or scoring."""
from hashlib import sha256
import json
import math

from scripts.e14_forecast import ROOT, forecast, verify
from scripts.e14_sizes import SIZES

P2 = 'b8f2d5d406d16cf30dbb2a5122bd01006c9ab7733b31340d97922997648d08bd'


def checked(raw):
    if sha256(raw).hexdigest() != P2:
        raise ValueError('P2 transfer mismatch')
    record = json.loads(raw)
    if record['device'] != 'Tesla T4' or record['seed'] != 14500:
        raise ValueError('Wrong device or seed')
    cells = {}
    for r in record['results']:
        mode, arm, size = r['mode'], r['arm'], r['size']
        key = mode, arm, size
        if key in cells or not 0 < r['peak_bytes'] <= r['reserved_bytes'] <= record['memory']:
            raise ValueError(key)
        cells[key] = r
        if r.get('oom'):
            if size == 16:
                raise ValueError('Baseline failed')
            continue
        lanes = 2 if mode in ('serial', 'concurrent') else 1
        seconds = r['seconds']
        decode = mode == 'decode'
        rows = 8192 if decode else size * 16 * lanes
        if (len(seconds) != (4 if decode else 16) or not all(math.isfinite(t) and t > 0 for t in seconds)
                or not math.isclose(r['rows_s'], rows / sum(seconds))):
            raise ValueError(f'Invalid timing: {key}')
        if decode:
            if not 0 <= r['changed'] <= rows or not 0 <= r['exhausted'] <= rows or (size == 16 and r['changed']):
                raise ValueError(f'Invalid output counts: {key}')
        elif len(set(r['hashes'])) != lanes or any(len(bytes.fromhex(h)) != 32 for h in r['hashes']):
            raise ValueError(f'Invalid lane fingerprints: {key}')
    if len(cells) != 67:
        raise ValueError('Incomplete P2 schedule')
    return cells


def summarize(cells):
    workload = forecast(verify())
    stages = tuple(workload['P']['by_stage'])
    report = {}
    for size in SIZES:
        train = {a: cells['single', a, size] for a in stages}
        decode = {a: cells['decode', a, size] for a in stages if a != 'prefix'}
        update_hours, decode_hours = {}, {}
        for phase, work in workload.items():
            if not any(c.get('oom') for c in train.values()):
                update_hours[phase] = sum(16 * n / train[a]['rows_s'] for a, n in work['by_stage'].items()) / 3600
            if not any(c.get('oom') for c in decode.values()):
                decode_hours[phase] = sum(n * sum(decode[a]['seconds']) for a, n in work['panels_by_arm'].items()) / 3600
        report[size] = dict(update_hours=update_hours, decode_hours=decode_hours,
            peak_MiB=max(c['peak_bytes'] for c in train.values()) / 2**20,
            mismatches={a:c.get('changed') for a,c in decode.items()})
    sharing = {}
    for a in stages:
        serial, concurrent = (cells[m, a, 16] for m in ('serial', 'concurrent'))
        sharing[a] = dict(speedup=concurrent['rows_s']/serial['rows_s'],
                          identical=serial['hashes'] == concurrent['hashes'])
    return dict(sizes=report, two_lanes=sharing)


if __name__ == '__main__':
    print(json.dumps(summarize(checked((ROOT/'p2.json').read_bytes())), indent=2))
