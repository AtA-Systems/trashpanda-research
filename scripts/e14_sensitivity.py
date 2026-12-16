"""14A selected-validation variation and prospective design sensitivity only."""
import numpy as np

from scripts import e14_precision as precision, e14_variation as variation


def sensitivity(records):
    """Project six contrast widths in the label order of the measured summary."""
    measured = variation.describe(64, records)
    worlds = 256
    floor = precision.CASES['conservative'][2]
    sd = np.maximum(floor, measured['between_seed_sd_pp'])
    world_se = np.asarray(measured['conditional_world_se_pp']) * np.sqrt(
        measured['worlds_per_task'] / worlds)
    scenarios = []
    for n in (5, 10, 20):
        se = np.sqrt(sd**2 / n + world_se**2)
        scenarios.append(dict(seeds=n, worlds_per_task=worlds,
                              bonf_t_half_width_pp=(precision.t_critical(n-1) * se).tolist()))
    return dict(
        scope='Descriptive and prospective only; no inference or decisions.',
        measured=measured, seed_sd_floor_pp=floor, planning_seed_sd_pp=sd.tolist(),
        projected_world_se_pp=world_se.tolist(), scenarios=scenarios,
        caveats=[
            'Only two tuning seeds after validation selection: small n makes SD unstable; '
            'even the 4 pp floor may miss rare failures.',
            'Assume conditional world SE scales with inverse square root of worlds per task; '
            'hold it fixed across seed counts and add seed and world variances.',
            'Six-contrast Bonferroni t widths are planning scenarios, not confidence intervals. '
            'Decision-rule coverage is not established: small samples, ceiling effects and '
            'rare failures can cause undercoverage or degenerate bootstrap estimates.',
        ])
