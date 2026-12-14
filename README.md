# Trashpanda research

[Findings and experiment catalogue](https://github.com/AtA-Systems/trashpanda/wiki/Cognition-Experiments) · [Research journal](https://github.com/AtA-Systems/trashpanda/wiki/Cognition-Journal) · [Roadmap](https://github.com/AtA-Systems/trashpanda/wiki/Cognition-Roadmap)

This repository holds [protocols](docs/experiments), [runners](scripts),
[measurements](reports/cognition) and [reproducibility tests](tests). Read the
findings in the Wiki. The [software](https://github.com/AtA-Systems/trashpanda)
does not depend on this repository.

## Verify without training a research model

Use Linux, Git with symlink support, Python 3.11 and [uv](https://docs.astral.sh/uv/).

```sh
git clone --recurse-submodules https://github.com/AtA-Systems/trashpanda-research.git
cd trashpanda-research
uv venv --python 3.11
uv pip install -c upstream/ci/constraints-py311.txt -e './upstream[test,provenance]'
# No checkpoints, GPU, network calls or training needed for the evidence checks.
.venv/bin/python -m pytest -q tests/test_published_evidence.py tests/test_cognition_milestone.py
# Full offline suite includes small CPU training fixtures.
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest -q
```

For an existing clone run `git submodule update --init` after switching revisions.
Use `.venv/bin/python -m trashpanda` in place of `uv run trashpanda` in historical
commands, from this directory, always writing to a fresh location under `runs/`.
Never overwrite the published outputs. Historical GPU runs need the environments,
private checkpoints and access described in their respective plans; passing the
CPU tests does not repeat training.

## Source identity

The `upstream` submodule pins [the last combined publication](https://github.com/AtA-Systems/trashpanda/commit/f90a4261c8c8f9723967ab5fec7432af5340a151).
`src` points to its source tree because original runners hash files at those exact
paths. This also preserves the historical baseline, FLOP accounting and `cognition
compare` command. The upstream checkout is a dependency, **not** a second place
to run tests or edit studies. Earlier training and evaluation revisions recorded
in the plans refer to the software repository, not the filtered commit IDs here.
[History mapping](history-map.txt) pairs original commits with the extracted ones.
The [comparison publication manifest](reports/cognition/comparison/publication-manifest.json)
covers Markdown as well as data, so those original report files remain immutable.

## Contribute

Follow the [research workflow](https://github.com/AtA-Systems/trashpanda/wiki/Research-Workflow).
Keep [discussions](https://github.com/AtA-Systems/trashpanda/discussions),
[issues](https://github.com/AtA-Systems/trashpanda/issues) and
[milestones](https://github.com/AtA-Systems/trashpanda/milestones) in the software
project. Use `AtA-Systems/trashpanda#81` rather than a bare issue number here.
Open research pull requests here, and reusable software changes upstream.
Pin software revisions per study; don't advance a historical dependency in place.
Publish new findings and limitations on the Wiki with commit links back to the
raw evidence. [Experiment 12](reports/cognition/interface-fidelity) is a completed evaluation
of the original M1 checkpoints. No training was performed.
