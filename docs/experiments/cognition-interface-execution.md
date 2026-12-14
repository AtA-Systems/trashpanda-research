# COG-EXP-012 · Execution v1

[Issue #81](https://github.com/AtA-Systems/trashpanda/issues/81) · [Design](cognition-interface-fidelity.md) · [Execution manifest](../../reports/cognition/interface-fidelity/plan.json)

Adopt the unchanged candidate design, including the five-point triage margin,
three original checkpoints and paired analysis. This execution record supersedes
the candidate's pending-approval status, not its methods. No training. The
project authorization is for one evaluation only; this document does not grant
others permission to use paid resources.

Use the recursive checkout, with `PYTHONPATH=src:.` and the environment described
in the manifest. Obtain the three private M1 `boundary-11-00000.tar.gz` files.
Keep them out of Git. The offline check accepts any order and any filenames:

```sh
python -m scripts.run_fidelity "$A" "$B" "$C"
```

Do not allocate before this passes. Set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before
starting Python. Record the original allocation start on the controller, enforce
an external one-hour stop including setup and release, and never reset the clock.
Run once, with a fresh private output directory:

```sh
python -m scripts.run_fidelity "$A" "$B" "$C" --allocated-at "$START_EPOCH" --output runs/interface-v1
```

The last five minutes are reserved for transfer and shutdown. After validation,
require at least 1.25 times the linearly projected test duration in the remaining
work window. Verify all eight published digests before treating a run as complete.
Report allocation costs separately from model timings. No incomplete-run estimates,
no retraining, and no fallback checkpoint or automatic replacement allocation.
