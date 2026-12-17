"""Synthetic 14F contracts. No historical data, real job dispatch or test-seed draws."""
from copy import deepcopy
import json
import random

import pytest

from scripts import e14_mod, e14f_design, e14f_evidence as ev, e14f_fit, e14f_identity as ident
from scripts import e14f_panel as panel, e14f_runner as runner, e14f_score, role_data
from scripts.e14_lock import digest
from tests.test_e14f_decision import result
from tests.test_e14f_fit import synthetic_history
from trashpanda.provenance.core import canonical_bytes


def local():
    groups = {}
    for group, n in ident.ROWS.items():
        valid = 2*([64]*n + [0]*(16-n))
        groups[group] = dict(loss=.0001, valid=valid, mse=[.0001 if v else 0. for v in valid], wrong_validity=0)
    return dict(groups=groups, loss=.0001, max_slot_mse=.0001, wrong_validity=0, certified=True)


def synthetic_modules(job):
    if job['stage'] == 'refit':
        return dict(component_sha=digest(job['key']), tokenizer_sha=ident.vocab(job['language']).identity)
    out = {}
    for name in ident.module_names(job):
        out[name] = digest([job['seed'], name])
        if name not in ('core', 'anchor'):
            out[name+'-tokenizer'] = ident.vocab(name).identity
    return out


def make_fit():
    manifest = ev.manifest('e'*40, runner.source_sha(), 'b'*64, 'c'*64, 500)
    publications, checkpoints = [], {}
    for i, (job, tick) in enumerate(ev.schedule(e14f_design.design())):
        parent = checkpoints.get(job['parent'])
        h = checkpoints[job['key']] = digest(['fake', i])
        identity = dict(job=job, manifest_sha=digest(manifest), step=tick, parent_sha=parent)
        hashes, cert = synthetic_modules(job), None
        anchor = digest([job['parent'], 'unused'])
        if job['stage'] == 'refit':
            anchor = digest([int(job['parent'].split('-')[1]), 'anchor'])
            if job['role'] == 'encoder' and tick == job['end']:
                cert = dict(**ident.binding(job, digest(manifest), h, parent, anchor, hashes), local=local())
        publications.append(dict(identity=identity, sha=h, verified_at=502+i, modules=hashes,
                                 certificate=cert, history=synthetic_history(job, tick, anchor)))
    first = publications[0]
    drill = dict(identity=first['identity'], checkpoint_sha=first['sha'], restored_at=502.5,
                 history_sha=digest(first['history']))
    return dict(manifest=manifest, publications=publications, drill=drill,
                seal=ev.seal(manifest, publications, drill, 615))


def fake_load(job, manifest_sha, root, device, parent_sha, step, sha):
    assert device == 'cpu' and step == job['end']
    anchor = digest([int(job['parent'].split('-')[1]), 'anchor']) if job['stage'] == 'refit' else 'a'*64
    return job, synthetic_history(job, step, anchor)


def fake_score(scope, model, prefix, parts, groups):
    tags = ['incumbent-en', 'incumbent-es'] if scope == 'main' else ['fresh-en', 'fresh-es', 'original']
    measured = result(e14f_score.routes(scope), tags)
    hashes = synthetic_modules(model)
    if prefix:
        for name, h in synthetic_modules(prefix).items():
            hashes[('prefix_'+name) if name in ('core', 'anchor') else name] = h
        for (role, lang), part in parts.items():
            name = f'{role}-fresh-{lang}'
            hashes[name] = digest(part['key'])
            hashes[name+'-tokenizer'] = ident.vocab(lang).identity
    return dict(measured, partner_hashes=hashes, after_hashes=hashes.copy())


@pytest.fixture(scope='module')
def fixture_bundle():
    fitted = make_fit()
    previous, scores = digest(fitted['seal']), []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(e14f_fit, 'load', fake_load)
        patch.setattr(runner, 'modules', lambda job, model: synthetic_modules(model))
        patch.setattr(e14f_score, 'score', fake_score)
        patch.setattr(panel, 'check', lambda _: None)
        for i in range(10):
            claim = ev.claim_for(fitted, i, previous, 620+2*i)
            out = runner._terminal(fitted, claim, None, 'cpu', lambda: b'{}')
            out['finished_at'] = 621+2*i
            row = dict(claim=claim, output=out, output_sha=digest(out))
            scores.append(row)
            previous = digest(row)
    return dict(fitted=fitted, scores=scores)


def test_all_receipts_and_independent_verdict(fixture_bundle):
    raw = json.dumps(fixture_bundle).encode()
    m, h = digest(fixture_bundle['fitted']['manifest']), digest(fixture_bundle)
    decision = ev.offline(raw, m, h)
    assert decision['verdict'] == 'pass' and decision['certified_count'] == 10
    assert len(decision['swap_cells']) == 32 and len(decision['parent_cells']) == 160
    canonical_bytes(decision)
    for blob, pin, root in [(raw, '0'*64, h), (raw, m, '0'*64), (raw[:-1], m, h),
                            (b'{"scores":[],"scores":[]}', m, h)]:
        assert ev.offline(blob, pin, root) == dict(verdict='invalid/incomplete')


def test_exact_resume_and_no_terminal_reuse(fixture_bundle):
    fitted = fixture_bundle['fitted']
    m, pubs = fitted['manifest'], fitted['publications']
    job, parent, resume = runner.next_fit(m, pubs[:1])
    assert job['stage'] == 'prefix' and parent is None and resume == (250, pubs[0]['sha'])
    job, parent, resume = runner.next_fit(m, pubs[:5])
    assert job['stage'] == 'S' and parent == pubs[4]['sha'] and resume is None
    with pytest.raises(ValueError, match='unfinished'):
        runner.next_fit(m, pubs)


def test_reject_bad_seal_even_if_redigested(fixture_bundle):
    base = fixture_bundle['fitted']
    for change in ('dependency', 'history', 'duplicate', 'component', 'cert', 'anchor', 'role', 'timing', 'gap'):
        data = deepcopy(base)
        pubs = data['publications']
        encoder = pubs[52]
        if change == 'dependency':
            pubs[5]['identity']['parent_sha'] = pubs[3]['sha']
        elif change == 'history':
            pubs[1]['history'][0]['loss'] += 1
        elif change == 'duplicate':
            pubs[2]['sha'] = pubs[1]['sha']
        elif change == 'component':
            encoder['modules']['component_sha'] = '0'*64
        elif change == 'cert':
            encoder['certificate'] = pubs[55]['certificate']
        elif change == 'anchor':
            pubs[5]['modules']['anchor'] = '0'*64
        elif change == 'role':
            encoder['identity']['job']['role'] = 'decoder'
        elif change == 'timing':
            data['drill']['restored_at'] = pubs[1]['verified_at']
        else:
            pubs.pop()
        with pytest.raises(ValueError):
            ev.seal(data['manifest'], pubs, data['drill'], 615)
    with pytest.raises(ValueError):
        ev.seal(base['manifest'], base['publications'], base['drill'], base['manifest']['deadline']-1800)


def test_unresolved_claim_blocked_and_no_order_changes(tmp_path, fixture_bundle):
    records = fixture_bundle['scores']
    claim = records[0]['claim']
    ev.lock(tmp_path, claim)
    with pytest.raises(FileExistsError):
        ev.lock(tmp_path, dict(claim, seal_sha='a'*64))
    fitted = fixture_bundle['fitted']
    for scores in (records[5:], records[:1]*2, [dict(claim=claim)], records[:9]):
        bad = dict(fitted=fitted, scores=scores)
        assert ev.offline(json.dumps(bad), digest(fitted['manifest']), digest(bad))['verdict'] == 'invalid/incomplete'


def test_worker_claim_is_consumed_before_scoring_failure(monkeypatch, tmp_path, fixture_bundle):
    # Both controllers are stubbed; no device, archive or actual panel access.
    fitted = fixture_bundle['fitted']
    monkeypatch.setattr(runner, 'approved', lambda *args, **kwargs: None)
    monkeypatch.setattr(runner, '_device', lambda *args: None)
    monkeypatch.setattr(runner, 'clock', lambda *args: 620)
    claim = runner.begin_claim(fitted, [], tmp_path/'external')
    assert claim == fixture_bundle['scores'][0]['claim']
    with pytest.raises(FileExistsError):
        runner.begin_claim(fitted, [], tmp_path/'external')

    def abort(*args):
        raise InterruptedError

    monkeypatch.setattr(runner, '_terminal', abort)
    with pytest.raises(InterruptedError):
        runner.score(fitted, [], claim, tmp_path/'worker', None)
    with pytest.raises(FileExistsError):
        runner.score(fitted, [], claim, tmp_path/'worker', None)
    assert not (tmp_path/'worker'/'scores').exists()


def test_score_substitution_even_with_matching_before_after(fixture_bundle):
    fitted = fixture_bundle['fitted']
    certs = {p['certificate']['job']: p['certificate'] for p in fitted['publications'] if p['certificate']}
    for index, name in [(0, 'core'), (0, 'encoder-incumbent-es'), (5, 'prefix_anchor'), (5, 'original'),
                        (5, 'encoder-fresh-en'), (5, 'decoder-fresh-es-tokenizer')]:
        row = deepcopy(fixture_bundle['scores'][index])
        out = row['output']
        for k in ('partner_hashes', 'after_hashes'):
            out['result'][k][name] = '0'*64
        with pytest.raises(ValueError):
            ev.verify_result(fitted, row['claim'], out, certs)
    for field in ('loaded', 'refit_checkpoints', 'claim_sha', 'panel', 'parent_sha', 'seal_sha'):
        row = deepcopy(fixture_bundle['scores'][5])
        out = row['output']
        if isinstance(out[field], dict):
            out[field][next(iter(out[field]))] = '0'*64
        else:
            out[field] = '0'*64
        with pytest.raises(ValueError):
            ev.verify_result(fitted, row['claim'], out, certs)


def test_gate_dimensions_malformed_numbers_and_boundary():
    for field, value in [('valid', [64]*32), ('mse', [0.]*31), ('loss', float('inf')),
                         ('wrong_validity', True), ('wrong_validity', -1)]:
        measurements = local()
        measurements['groups']['early'][field] = value
        with pytest.raises(ValueError):
            ident.gate(measurements)
    for field in ('loss', 'mse', 'wrong_validity'):
        measurements = local()
        if field == 'loss':
            measurements['loss'] = .001
            for row in measurements['groups'].values():
                row['loss'] = .001
        elif field == 'mse':
            measurements['max_slot_mse'] = measurements['groups']['late']['mse'][1] = .005
        else:
            measurements[field] = measurements['groups']['variables'][field] = 1
        with pytest.raises(ValueError, match='gate'):
            ident.gate(measurements)
        measurements['certified'] = False
        assert ident.gate(measurements) is False


def test_certificate_uses_true_14e_measurements_on_synthetic_rows(monkeypatch):
    rng = random.Random(998)
    pools = {'validation': {g: [role_data.intervene(rng, role_data.sample(rng, g, False)) for _ in range(32)]
                            for g in ident.ROWS}}
    job = e14f_design.design()['jobs'][10]
    model = e14_mod.build('S', 998, 'cpu', batch_size=64)
    with pytest.raises(ValueError, match='slice'):
        ident.check_slice(pools)
    monkeypatch.setattr(ident, 'SLICE', digest({g: [q[:2] for q in rows] for g, rows in pools['validation'].items()}))
    cert = ident.certificate(job, '1'*64, '2'*64, '3'*64, model.encoder_en, model.anchor, pools)
    assert ident.gate(cert['local']) is False and cert['local']['wrong_validity'] > 0
    assert cert['component_sha'] == ident.modules(job, model.encoder_en)['component_sha']
    assert model.encoder_en.training and model.anchor.training


def test_miniature_system_cold_load_and_both_score_scopes(monkeypatch, tmp_path):
    # Keep the actual losses, wire layout, vocabularies, certificate, state I/O,
    # forward hooks and joins. Shrink the model, clocks and number of worlds.
    plan = e14f_design.design()
    jobs = plan['jobs'] = [plan['jobs'][i] for i in (0, 1, 10, 11, 12, 13)]
    plan['batch'] = 16
    for i, job in enumerate(jobs):
        seed = 990 if i < 2 else 990+i
        job.update(seed=seed, deck=100000+seed, routes=100990, start=0 if not i else 4,
                   end=4 if not i else 12, updates=8 if i == 1 else 4)
        plan['schedules'][job['stage']] = dict(checks=[job['end']], saves=[job['end']])
    monkeypatch.setattr(e14f_fit, '_plan', lambda: plan)
    monkeypatch.setattr(e14f_design, 'design', lambda: plan)
    resolve = e14_mod.resolve
    monkeypatch.setattr(e14_mod, 'resolve', lambda name, args: resolve(name, dict(
        args, internal_width=32, ffn_width=64, working_slots=8, wire=dict(width=32, answer_slots=4, top_k=1))))
    monkeypatch.setattr(e14f_fit.e14_data, 'TRAIN', dict.fromkeys(ident.ROWS, 8))
    monkeypatch.setattr(e14f_fit.e14_metrics, 'WORLDS', 32)
    rng = random.Random(422)
    pools = {s: {g: [role_data.sample(rng, g, False) for _ in range(8)] for g in ident.ROWS}
             for s in ('en', 'es')}
    pools['validation'] = {g: [role_data.intervene(rng, role_data.sample(rng, g, False)) for _ in range(32)]
                           for g in ident.ROWS}
    slice_sha = digest({g: [q[:2] for q in rows] for g, rows in pools['validation'].items()})
    monkeypatch.setattr(ident, 'SLICE', slice_sha)
    groups = {g: [role_data.sample(rng, g, False) if g == 'one' else
                  role_data.intervene(rng, role_data.sample(rng, g, False)) for _ in range(2)] for g in ident.ROWS}
    monkeypatch.setattr(e14f_score, '_WORLDS', 2)
    monkeypatch.setattr(panel, 'check', lambda rows: rows if digest(rows) == digest(groups) else None)
    terminals, certs = {}, {}
    m = digest('mini')

    def publish(path, h, identity, history, hashes, cert):
        job = identity['job']
        entry = dict(modules=hashes, checkpoint_sha=h, history_sha=digest(history),
                     parent_sha=identity['parent_sha'], certificate_sha=digest(cert) if cert else None)
        if job['stage'] == 'refit':
            entry.update(ident.binding(job, m, h, entry['parent_sha'], history[-1]['anchor_sha'], hashes))
        if cert:
            certs[job['key']] = cert
        terminals[job['key']] = entry

    for job in jobs:
        parent = terminals[job['parent']]['checkpoint_sha'] if job['parent'] else None
        e14f_fit.run(job, m, pools, tmp_path, 'cpu', parent, None, publish, lambda: None)
    assert len(terminals) == 6 and len(certs) == 2
    fitted = {'seal': dict(manifest_sha=m, terminals=terminals)}
    for scope, paths in [('main', 4), ('replacement', 17)]:
        claim = dict(parent=jobs[1]['key'], scope=scope, checkpoints=ev.target(fitted['seal'], jobs[1], jobs, scope))
        out = runner._terminal(fitted, claim, tmp_path, 'cpu', lambda: canonical_bytes(groups))
        out['finished_at'] = 1
        ev.verify_result(fitted, claim, out, certs)
        assert len(out['result']['routes']) == paths
        assert all(len(cell['correct']) == e14f_design.QUESTIONS[g]
                   for g, cells in out['result']['cells'].items() for cell in cells.values())


def test_no_authorization_no_input_access(tmp_path):
    with pytest.raises(ValueError, match='approval'):
        runner.fit({}, [], None, None, tmp_path, None, None)
    with pytest.raises(ValueError, match='approval'):
        runner.score({'manifest': {}}, [], {}, tmp_path, None)
    with pytest.raises(ValueError, match='approval'):
        panel.materialize({'manifest': {}}, None)
    with pytest.raises(ValueError, match='approval'):
        runner.begin_claim({'manifest': {}}, [], tmp_path)
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match='content'):
        panel.check({g: [[{}]*arity for _ in range(256)] for g, arity in e14f_design.QUESTIONS.items()})
