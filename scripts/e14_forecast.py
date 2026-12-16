"""Verify 14A-P1 evidence and project update time, without a model or accelerator."""
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1] / 'reports/cognition/e14a'
P1 = '977090cece9405d3cf2454caa9d59bd82bda14da3898dd5c3280b2aff3bc1ed8'


def verify():
    raw = (ROOT / 'p1.json').read_bytes()
    if sha256(raw).hexdigest() != P1:
        raise ValueError('Pilot transfer digest mismatch')
    gpu, cpu = json.loads(raw), json.loads((ROOT / 'cpu.json').read_bytes())
    if gpu['device'] != 'Tesla T4' or set(gpu['stages']) != set(cpu['stages']):
        raise ValueError('Unexpected pilot hardware or stage set')
    for key in ('seed', 'methodology', 'blocks', 'endpoints'):
        if gpu[key] != cpu[key]:
            raise ValueError(key)
    for arm, row in gpu['stages'].items():
        times = row['seconds']
        expected = cpu['stages'][arm]
        if (row['routes'] != expected['routes'] or row['trainable'] != expected['trainable']
                or len(bytes.fromhex(row['replay'])) != 32 or len(times) != 20
                or not all(math.isfinite(t) and t > 0 for t in times)
                or not math.isclose(row['rows_per_second'], 16 / mean(times))
                or min(row[k] for k in ('peak_bytes', 'checkpoint_bytes', 'save_seconds', 'restore_seconds')) <= 0):
            raise ValueError(f'Invalid stage: {arm}')
    return gpu


def forecast(gpu):
    """One shared S/J prefix per seed within a phase. No cross-endpoint reuse."""
    stages = gpu['stages']
    endpoints = gpu['endpoints']['arms']
    result = {}
    for phase, seeds, configs in [('tuning', 2, 3), ('P', 5, 1), ('C', 5, 1)]:
        counts = {'prefix': 10000 * seeds}
        panels = {}
        for arm, record in endpoints.items():
            end = 20000 if phase == 'P' else record['C_steps']
            start = 10000 if arm in ('S', 'J') else 0
            counts[arm] = (end - start) * seeds * configs
            panels[arm] = (end // 250 - start // 250 + int(end % 250 != 0)) * seeds * configs
        result[phase] = dict(updates=sum(counts.values()), by_stage=counts,
            training_flops=sum(gpu['blocks'][a] * n // 4 for a, n in counts.items()),
            update_hours=sum(mean(stages[a]['seconds']) * n for a, n in counts.items()) / 3600,
            text_panels_before_extra_milestones=sum(panels.values()), panels_by_arm=panels)
    return result


if __name__ == '__main__':
    print(json.dumps(forecast(verify()), indent=2))
