"""Offline 14A design sensitivity. No fitted models, manifests or validation data."""
import json
from math import atan, cos, log, pi, sin, sqrt

import numpy as np

SEED = 14914
COMPARATORS = ('J', 'M', 'M+')
METRICS = ('paired', 'all_four')
LABELS = [f'{arm}-S {metric.replace("_", "-")}' for arm in COMPARATORS for metric in METRICS]
MARGIN = np.tile([2., 3.], 3)
ALPHA = .05
CASES = {
    # S rates, X-S means (pp), latent block SD (pp), rare S collapse probability
    'moderate': ((.955, .915), (0, 0), 2, 0),
    'conservative': ((.955, .915), (0, 0), 4, 0),
    'boundary': ((.955, .915), (2, 3), 2, 0),
    'ceiling': ((.999, .998), (0, 0), 0, 0),
    'identical': ((1., 1.), (0, 0), 0, 0),
    'rare_failure': ((1., 1.), (0, 0), 0, .04),
    'noisy_failure': ((.99, .98), (0, 0), 0, .04),
}


def t_critical(df, family=6):
    """Two-sided Bonferroni t quantile via x=sqrt(df)*tan(theta)."""
    if df < 1 or family < 1:
        raise ValueError('positive df and family required')

    def integral(theta):
        # Integral of cos(theta)**(df-1) from zero by reduction.
        a, b = theta, sin(theta)
        for k in range(2, df):
            a, b = b, (sin(theta) * cos(theta)**(k-1) + (k-1)*a) / k
        return a if df == 1 else b

    target = (1 - ALPHA / family) * integral(pi / 2)
    lo, hi = 0., 1000.
    for _ in range(60):
        mid = (lo + hi) / 2
        if integral(atan(mid / sqrt(df))) < target:
            lo = mid
        else:
            hi = mid
    return hi


def panel(rng, case, n, w, endpoints=1):
    """Binary nested successes. Return paired differences [seed,task,world,endpoint,6]."""
    base, gap, sd, rare = CASES[case]
    # One shock per comparator and block, shared by metrics and budgets.
    shock = rng.choice([-1., 1.], (n, 3, 1)) * sd
    rates = np.empty((n, 4, 2))
    rates[:, 0] = np.array(base) - .8 * (rng.random((n, 1)) < rare)
    rates[:, 1:] = np.array(base) + (shock + gap) / 100
    # Two perfectly correlated direction pairs. World difficulty persists across
    # blocks; half of comparator uniforms are shared with S. Budgets share rates.
    u = rng.random((2, w, endpoints, 2, 4))
    shared = rng.random(u[..., 1:].shape) < .5
    u[..., 1:] = np.where(shared, u[..., :1], u[..., 1:])
    if endpoints == 2:
        # Half of world profiles persist unchanged from C to P.
        same = rng.random((2, w, 1, 1)) < .5
        u[:, :, 1] = np.where(same, u[:, :, 0], u[:, :, 1])
    hits = u[None, ..., None] < rates[:, None, None, None, None, :, :]
    score = hits.mean(axis=4) * 100
    diff = score[..., 1:, :] - score[..., :1, :]
    return diff.reshape(n, 2, w, endpoints, 6), score[..., 0, :].mean(axis=(0, 1, 2))


def truth(case):
    _, gap, _, rare = CASES[case]
    return np.tile(gap, 3) + 80 * rare


def components(x):
    n, tasks, w = x.shape[:3]
    if n < 2 or w < 2 or tasks != 2 or x.shape[-1] != 6:
        raise ValueError('need replicated seeds and worlds, two tasks and six contrasts')
    blocks = x.mean(axis=(1, 2))
    world_var = x.mean(axis=0).var(axis=1, ddof=1).sum(axis=0) / (4*w)
    se = np.sqrt(blocks.var(axis=0, ddof=1) / n + world_var)
    return blocks, np.sqrt(world_var), se


def fallback(n, w):
    # Bounded differences: changing a seed changes the mean by <=200/n pp;
    # changing a single world in either task by <=100/w pp.
    return sqrt(.5 * (40000/n + 20000/w) * log(12/ALPHA))


def bootstrap(x, rng, draws):
    """Matched crossed max-t, studentizing each draw; one maximum per endpoint."""
    n, _, w, endpoints, _ = x.shape
    blocks, _, se = components(x)
    center = blocks.mean(axis=0)
    maxima = np.empty((draws, endpoints))
    world_only = np.empty((draws, endpoints, 6))
    by_world = x.transpose(1, 2, 0, 3, 4).reshape(2*w, -1)
    by_seed = x.reshape(n, -1)
    for start in range(0, draws, 128):
        b = min(128, draws-start)
        seeds = rng.multinomial(n, np.full(n, 1/n), size=b) / n
        worlds = rng.multinomial(w, np.full(w, 1/w), size=(b, 2)) / w
        rows = (worlds.reshape(b, -1) @ by_world / 2).reshape(b, n, endpoints, 6)
        world_only[start:start+b] = rows.mean(axis=1)
        mean = np.einsum('bi,biej->bej', seeds, rows)
        seed_v = np.einsum('bi,biej->bej', seeds, (rows-mean[:, None])**2) / (n-1)
        cols = (seeds @ by_seed).reshape(b, 2, w, endpoints, 6)
        task = np.einsum('btw,btwej->btej', worlds, cols)
        cols -= task[:, :, None]
        np.square(cols, out=cols)
        world_v = np.einsum('btw,btwej->bej', worlds, cols) / (4*(w-1))
        denom = np.sqrt(seed_v + world_v)
        # A failed studentization cannot silently shrink the maximum.
        t = np.divide(abs(mean-center), denom, out=np.full_like(mean, np.inf), where=denom > 1e-12)
        maxima[start:start+b] = t.max(axis=-1)
    rank = int(np.ceil((1-ALPHA)*draws)) - 1
    critical = np.partition(maxima, rank, axis=0)[rank]
    usable = np.isfinite(critical) & (se.min(axis=-1) > 1e-12)
    width = np.where(usable[:, None], np.where(usable, critical, 0)[:, None]*se, fallback(n, w))
    return width, usable, world_only.std(axis=0, ddof=1)


def decisions(mean, width):
    return np.where(mean+width <= MARGIN, 'competitive',
                    np.where(mean-width > MARGIN, 'inferior', 'inconclusive'))


def worked(rng):
    n, w, draws = 5, 256, 50000
    x, s = panel(rng, 'moderate', n, w, 2)
    blocks, world, se = components(x)
    mean = blocks.mean(axis=0)
    width, used, conditional = bootstrap(x, rng, draws)
    result = dict(case='moderate', blocks=n, worlds_per_task=w, draws=draws)
    for i, endpoint in enumerate(('C', 'P')):
        methods = {}
        for label, h in [('max_t_or_fallback', width[i]), ('bonf_t', t_critical(n-1)*se[i]),
                         ('bounded', np.full(6, fallback(n, w)))]:
            methods[label] = dict(lower=np.maximum(-100, mean[i]-h).tolist(),
                                  upper=np.minimum(100, mean[i]+h).tolist(),
                                  decision=decisions(mean[i], h).tolist())
        result[endpoint] = dict(mean=mean[i].tolist(), by_seed=blocks[:, i].tolist(),
                                block_sd=blocks[:, i].std(axis=0, ddof=1).tolist(),
                                leave_one_out=((n*mean[i]-blocks[:, i])/(n-1)).tolist(),
                                world_se=world[i].tolist(), world_boot_sd=conditional[i].tolist(),
                                s_branch=s[i].tolist(), max_t_used=bool(used[i]), methods=methods)
    return result


def simulate(case, n, w, trials, draws, seed):
    rng, boot_rng = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
    target = truth(case)
    q = t_critical(n-1)
    counts = {}
    failures = 0
    for _ in range(trials):
        x, s = panel(rng, case, n, w)
        blocks, _, se = components(x)
        mean = blocks.mean(axis=0)[0]
        bounded = np.full(6, fallback(n, w))
        widths = {'bounded': bounded, 'bonf_t': q*se[0] if se.min() > 0 else bounded}
        if draws:
            h, used, _ = bootstrap(x, boot_rng, draws)
            widths['max_t_or_fallback'] = h[0]
            failures += int(not used[0])
        for name, h in widths.items():
            d = decisions(mean, h)
            passed = (d == 'competitive').all()
            counts.setdefault(name, []).append([
                (abs(mean-target) <= h).all(), passed, passed and (s[0] >= [95, 90]).all(),
                (d == 'inferior').any(), (d == 'inconclusive').any(),
                ((d == 'competitive') & (target > MARGIN)).any(), h.mean()])
    keys = ('family_coverage', 'six_pass', 'six_plus_branch_floors', 'any_inferior',
            'any_inconclusive', 'any_false_competitive', 'mean_half_width_pp')
    methods = {}
    for name, samples in counts.items():
        stats = dict(zip(keys, np.mean(samples, axis=0).tolist()))
        p = stats['family_coverage']
        z = 1.96
        center = trials*p + z*z/2
        radius = z*sqrt(trials*p*(1-p) + z*z/4)
        stats['coverage_mc_wilson95'] = [(center+d)/(trials+z*z) for d in (-radius, radius)]
        methods[name] = stats
    return dict(case=case, n=n, w=w, trials=trials, draws=draws, seed=seed,
                bootstrap_fallbacks=failures if draws else None, methods=methods)


def study():
    rows = []
    for case in CASES:
        for n, w in [(5, 256), (10, 256), (20, 256), (5, 128)]:
            draws = 399 if (n, w) == (5, 256) else 0
            rows.append(simulate(case, n, w, 300, draws, SEED+1+len(rows)))
    return dict(status='synthetic planning only; no validation variance measured', seed=SEED,
                numpy=np.__version__, labels=LABELS, scenarios=CASES, grid=rows,
                seed_only_pp=[dict(n=n, sd=sd, ordinary=t_critical(n-1, 1)*sd/sqrt(n),
                                   bonf_t=t_critical(n-1)*sd/sqrt(n))
                              for n in (5, 10, 20, 40) for sd in (1, 2, 4)],
                worked=worked(np.random.default_rng(SEED)))


if __name__ == '__main__':
    print(json.dumps(study(), indent=2, allow_nan=False))
