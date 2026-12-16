"""14B/C terminal inference microbenchmark. No targets, scoring or split loading."""
import math
from time import perf_counter

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
import transformers

from scripts import e14_data, e14_decode, e14_lm, e14_mod, e14_profile
from trashpanda.cognition.costs import frozen_parameters

WARMUPS, MEASURED = 3, 12


def _panel(validation):
    # Same long prompts across arms; no hidden sequence-length microbatching.
    if set(validation) != set(e14_data.TRAIN):
        raise ValueError("Expected pools['validation'], not a split collection")
    worlds = [world for group in ('early', 'late') for world in validation[group][:4]]
    if len(worlds) != 8 or any(len(world) != 4 for world in worlds):
        raise ValueError('Expected four validation quartets per branching group')
    return [task for world in worlds for task in world]


def _trace_steps(model, dst, lm, generate):
    """Trace one full-length row. Work is linear in rows at equal prefix length."""
    decoder = model.lm if lm else model.get_submodule('decoder_' + dst)
    eos = e14_lm.IDS['<eos>'] if lm else decoder.tokenizer.EOS
    cumulative = []
    with e14_profile.Products() as products:
        def checkpoint(module, args, output):
            cumulative.append(sum(products.products.values()))
            # Only the untimed trace suppresses EOS. Token identity cannot affect
            # matrix shapes; use a finite value to preserve decoder checks.
            logits = output.logits if lm else output
            logits[:, -1, eos] = torch.finfo(logits.dtype).min

        with decoder.register_forward_hook(checkpoint):
            total, ops = e14_profile.trace(lambda: generate(1))
    if (len(cumulative) != e14_lm.GENERATION or cumulative[-1] != total
            or any(a >= b for a, b in zip([0] + cumulative, cumulative))):
        raise ValueError('Incomplete generation trace')
    return cumulative, ops


def _cost(cumulative, steps):
    total = cumulative[steps - 1]
    return dict(steps=steps, prefill=cumulative[0], generation=total - cumulative[0], total=total)


def _measure(generate, size, device, cumulative):
    def clock():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        return perf_counter()

    for _ in range(WARMUPS):
        generate(size)
    seconds = []
    for _ in range(MEASURED):
        start = clock()
        outputs = generate(size)
        seconds.append(clock() - start)
        # Include the EOS prediction unless the generator exhausted its budget.
        lengths = [len(text.split()) + int(not exhausted) for text, exhausted in outputs]
        if len(lengths) != size or not all(1 <= n <= len(cumulative) for n in lengths):
            raise ValueError('Invalid generation lengths')
        if len(seconds) > 1 and lengths != previous:
            raise ValueError('Unstable greedy lengths on repeated panel')
        previous = lengths
    ordered = sorted(seconds)
    latency = {f'p{p}': 1000 * ordered[math.ceil(p * MEASURED / 100) - 1] for p in (50, 90, 95, 99)}
    return dict(latency_ms=latency, samples_ms=[1000 * t for t in seconds],
                answers_per_second=size * MEASURED / sum(seconds), generated_lengths=lengths,
                flops_per_answer=dict(actual=_cost(cumulative, max(lengths)),
                                      fixed=_cost(cumulative, len(cumulative))))


def profile(model, validation):
    """Profile an existing terminal model and the verified e14_stream validation dict."""
    rows = _panel(validation)
    parameter = next(model.parameters())
    device = parameter.device
    lm = model.arm in ('M', 'M+')
    decode = e14_decode.decode_cached if lm else e14_decode.decode
    routes = {}
    modes = {module: module.training for module in model.modules()}
    fastpath = torch.backends.mha.get_fastpath_enabled()
    try:
        # Expose matrix products to dispatch instead of opaque fused MHA ops.
        torch.backends.mha.set_fastpath_enabled(False)
        model.eval()
        with frozen_parameters(model), sdpa_kernel(SDPBackend.MATH), torch.autocast(device.type, enabled=False):
            for src, dst in e14_profile.ROUTES:
                lengths = {len(e14_lm.prompt(task, src, dst)) for task in rows}
                if len(lengths) != 1:
                    raise ValueError('Expected a single prompt length')

                def generate(size):
                    return decode(model, rows[:size], src, dst)

                cumulative, ops = _trace_steps(model, dst, lm, generate)
                route = {str(n): _measure(generate, n, device, cumulative) for n in (1, 32)}
                route.update(input_tokens=lengths.pop() if lm else e14_mod.INPUT_LENGTH,
                             cumulative_flops_per_answer=cumulative, fixed_ops_per_answer=ops)
                routes[src + '-' + dst] = route
    finally:
        torch.backends.mha.set_fastpath_enabled(fastpath)
        for module, training in modes.items():
            module.training = training
    return dict(
        arm=model.arm, routes=routes, warmups=WARMUPS, measured=MEASURED,
        device=torch.cuda.get_device_name(device) if device.type == 'cuda' else str(device),
        precision=str(parameter.dtype), matmul_precision=torch.get_float32_matmul_precision(),
        software=dict(torch=str(torch.__version__), transformers=transformers.__version__,
                      cuda=torch.version.cuda, kernels='math SDPA; MHA fast path and autocast off'),
        cache_policy=('fresh native KV per call, one equal-length batch' if lm else
                      'one source/core pass per call; full decoder prefix each step, no KV or route sharing'),
        limits=dict(generation_tokens=e14_lm.GENERATION, batches=[1, 32],
                    panel='validation only: first four early then four late quartets; batch 1 uses first row',
                    scope='Repeated branching panel, not population latency; nearest-rank tails from 12 calls',
                    timing='Synchronized wall time including rendering, transfers and text generation; no scoring',
                    flops='Dense/attention only, multiply-add=2. Single-row trace through forced ceiling; '
                          'prefill includes first prediction. Actual charges batch maximum including EOS and '
                          'finished-row padding. Excludes elementwise ops, routing, transfers and kernel overhead.'))
