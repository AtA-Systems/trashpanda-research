"""14G proposal only: offline ledger and decision arithmetic. No data or checkpoints."""
import json
import math
from scripts import e14_lock, e14f_design

ARMS = ('continue-row', 'reset-row', 'continue-all')
STEPS = 1024
TASKS = ('one', 'early', 'late', 'variables')
# Case, challenge, matched stress control, diagnostic slot (never passed to the screen).
CASES = (('D0', '14D-15001', '14D-15005', 1),
         ('D2', '14D-15009', '14D-15013', 1),
         ('F2', '14F-refit-17108', '14F-refit-17104', 17))


def roster():
    d = [dict(key=t['key'], parent=t['parent_key'], language=t['language'])
         for t in e14_lock.refits() if t['role'] == 'encoder']
    f = [dict(key=t['key'], parent=t['parent'], language=t['language'])
         for t in e14f_design.design()['jobs'] if t.get('role') == 'encoder']
    return d+f


def screen(loss, wrong, peaks):
    """Given verified group aggregates and 32 across-task slot maxima (absent = 0)."""
    if (type(wrong) is not int or wrong < 0 or len(peaks) != 32 or
            any(type(x) not in (float, int) or not math.isfinite(x) or x < 0 for x in [loss, *peaks])):
        raise ValueError('Invalid local measurements')
    hot = [i for i, value in enumerate(peaks) if value >= .005]
    if not wrong and not hot and loss < .001:
        return 'keep', None
    if not wrong and len(hot) == 1:
        return 'repair', hot[0]
    return 'reject', None


def localized(*, broken, repaired, donor_repaired, reproduced, mask_repaired, neighbor_repaired, new_errors):
    counts = [repaired, donor_repaired, reproduced, mask_repaired, neighbor_repaired]
    if (any(type(n) is not int or not 0 <= n <= 384 for n in [broken, *counts, new_errors])
            or max(counts) > broken or new_errors > 384-broken):
        raise ValueError('Invalid transition counts')
    if broken < 10:
        return 'low-signal'
    ok = (10*repaired >= 9*broken and 5*min(donor_repaired, reproduced) >= 4*broken
          and 10*max(mask_repaired, neighbor_repaired) <= broken and new_errors <= 4)
    return 'localized' if ok else 'not-localized'


def integration(breaks):
    if (len(breaks) != 8 or any(type(n) is not int or not 0 <= n <= 96 for n in breaks)):
        raise ValueError('Need eight complete 96-world cells')
    return max(breaks) <= 4


def nominate(passes):
    """Verified per-run gate results only. No rescue by pooling across cases or arms."""
    if set(passes) != set(ARMS) or any(type(v) is not list or len(v) != 6 or
            any(type(b) is not bool for b in v) for v in passes.values()):
        raise ValueError('Incomplete comparison')
    return next((arm for arm in ARMS[:2] if all(passes[arm])), None)


def plan():
    inputs = roster()
    jobs = []
    for i, (case, failed, control, slot) in enumerate(CASES):
        for stress, key in enumerate((failed, control)):
            seed = 18000+2*i+stress
            for arm in ARMS:
                jobs.append(dict(key=f'14G-{seed}-{arm}', case=case, input=key, stress=bool(stress),
                                 forced_slot=slot if stress else None, arm=arm, deck=100000+seed,
                                 reset_seed=seed if arm == 'reset-row' else None,
                                 peak=.0003 if arm == 'continue-all' else .003, updates=STEPS))
    return dict(study='14G', version=1, status='proposal', baseline='e3e6b75d011c639c95200a5d6ab6b49419c9c151',
                software=e14_lock.SOFTWARE, pools=e14_lock.POOLS, sources=inputs, cases=CASES,
                validation=dict(screen=[0,32], audit=[32,128], tasks=TASKS, destinations=['en','es']),
                batch=64, warmup=64, checks=[0,64,256,512,1024], saves=[512,1024], jobs=jobs,
                totals=dict(fits=len(jobs), updates=STEPS*len(jobs), presentations=64*STEPS*len(jobs),
                            matched_presentations=64*STEPS*6, audited_cells=8*(len(inputs)+len(jobs))))


if __name__ == '__main__':
    p = plan()
    print(json.dumps(dict(plan=p, plan_sha256=e14_lock.digest(p)), indent=2))
