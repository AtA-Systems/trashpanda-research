"""Render the matched results and aggregate the raw slot diagnostics offline."""
from collections import defaultdict
from statistics import fmean

from scripts.verify_d13 import REPORT, _read


def interval(estimate):
    lo, hi = estimate['ci95']
    return f"{100*estimate['mean']:.2f} [{100*lo:.2f}, {100*hi:.2f}]"


def rates(summary):
    metrics = ('accuracy', 'quartet_accuracy', 'paired', 'relevant', 'irrelevant',
               'all_four', 'exhausted', 'fidelity')
    yield '# Matched evaluation · COG-EXP-013D\n'
    yield ('Percent. A/B averages the two original questions; individual averages all four. '
           'Pairs require both correct. Exhaustion and form use all four outputs. '
           'Brackets are descriptive 95% intervals over matched worlds conditional on these fits. '
           'Seed order: 13100, 13101, 13102. No multiplicity adjustment. See [all estimates](summary.json).\n')
    for group, block in summary['groups'].items():
        yield f'## {group}\n'
        yield '| Path | A/B | Individual | Paired [95%] | A+relevant | A+irrelevant | All four | Exhaustion | Form | Paired by seed |'
        yield '|---|---:|---:|---:|---:|---:|---:|---:|---:|---|'
        for cell, estimates in block['cells'].items():
            line = [cell.replace('->', ' → ')]
            for k in metrics:
                if k == 'paired':
                    line.append(interval(estimates[k]))
                else:
                    line.append(f"{100*estimates[k]['mean']:.2f}" if k in estimates else '—')
            line.append(' / '.join(f'{100*v:.2f}' for v in estimates['paired']['by_seed'].values()))
            yield '| ' + ' | '.join(line) + ' |'
        yield '\nPaired losses (percentage points). Positive means worse. T1 is secondary only.\n'
        yield '| Path | Reference − path | Same − cross | T0 − T1 |'
        yield '|---|---:|---:|---:|'
        for cell, loss in block['reference_loss'].items():
            line = [cell.replace('->', ' → '), interval(loss)]
            for k in ('cross_penalty', 'template_drop'):
                line.append(interval(block[k][cell]) if cell in block[k] else '—')
            yield '| ' + ' | '.join(line) + ' |'
        yield ''


def masks(diagnostics):
    yield '# Input alignment and validity · COG-EXP-013D\n'
    yield ('Pool 3 seeds × 256 worlds × 4 members per row. Alignment is mean squared error '
           'on valid target slots, before thresholding. Mask metrics describe the actual inputs '
           'after any forced-valid fallback. Error and fallback counts are totals.\n')
    groups = defaultdict(list)
    for seed in diagnostics.values():
        for r in seed:
            groups[r['template'], r['lang'], r['group']].append(r)
    yield '| Template | Input | Task | Fact MSE | Query MSE | Exact mask % | Missing slots | Spurious slots | Fallbacks |'
    yield '|---|---|---|---:|---:|---:|---:|---:|---:|'
    for (template, lang, group), rows in sorted(groups.items()):
        values = [f'T{template}', lang, group]
        for bank in ('fact', 'query'):
            values.append(f"{fmean(r['alignment'][bank] for r in rows):.6f}")
        values.append(f"{100*fmean(r['exact_mask'] for r in rows):.2f}")
        for k in ('missing', 'spurious'):
            values.append(str(sum(len(r[k]) for r in rows)))
        values.append(str(sum(r['forced_valid'] for r in rows)))
        yield '| ' + ' | '.join(values) + ' |'
    for start, label in [(0, 'Fact'), (16, 'Query')]:
        yield f'\n## {label} bank · per-slot validity accuracy (%)\n'
        positions = range(start, start+16)
        yield '| Template / Input / Task | ' + ' | '.join(map(str,positions)) + ' |'
        yield '|---|' + '---:|'*16
        for (template, lang, group), rows in sorted(groups.items()):
            acc = [f"{100*fmean(r['valid'][i] == r['target_valid'][i] for r in rows):.2f}" for i in positions]
            yield f'| T{template} / {lang} / {group} | ' + ' | '.join(acc) + ' |'


def tables():
    yield 'matrix.md', '\n'.join(rates(_read(REPORT/'summary.json'))).rstrip() + '\n'
    yield 'masks.md', '\n'.join(masks(_read(REPORT/'diagnostics.json.gz'))) + '\n'


if __name__ == '__main__':
    for name, text in tables():
        (REPORT/name).write_text(text)
