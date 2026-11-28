# Contributing to AuNR-SMA

Thank you for helping. AuNR-SMA backs a published article, so the first rule is that **changes must
not alter published results** (see [below](#the-no-behaviour-change-policy)).

## Development set-up

Install [uv](https://docs.astral.sh/uv/), then:

```bash
git clone https://github.com/smglsn12/AuNR-SMA.git
cd AuNR-SMA
uv sync            # creates .venv with the package (editable) and the dev tools, from uv.lock
```

Run every command through `uv run` (for example `uv run pytest`); there is no need to activate the
environment. To add a dependency use `uv add <package>` (or `uv add --dev <package>` for a tool)
and commit the updated `uv.lock`; CI installs with `uv sync --locked` and fails if the lock file is
stale.

## Tests

```bash
uv run pytest                     # unit tests; dataset tests are skipped without the data
uv run pytest -m "not slow"       # skip the long-running fits
```

Tests marked `@pytest.mark.data` need the dataset (see [docs/data.md](docs/data.md)). Point the
suite at it to run them:

```bash
AUNR_SMA_DATA=/path/to/aunr-sma-data uv run pytest
AUNR_SMA_DATA=/path/to/aunr-sma-data uv run pytest -m data    # only the dataset tests
```

CI has no copy of the dataset, so run the data tests locally before opening a pull request that
touches numerical code. When writing tests:

- Unit tests use small synthetic inputs and no data. Put them in `tests/<area>/test_*.py`.
- Regression tests compare against golden values recorded from v0. Mark them `@pytest.mark.data`
  (and `@pytest.mark.slow` if they fit spectra). Store the values as small JSON or CSV files under
  `tests/fixtures/<area>/`, each with a note of where the value came from (notebook and cell, or
  harness run).

## Lint and format

[Ruff](https://docs.astral.sh/ruff/) checks and formats the code; its settings are in
`pyproject.toml` (100-character lines, numpy-style docstrings).

```bash
uv run ruff check --fix
uv run ruff format
```

[pre-commit](https://pre-commit.com/) runs ruff and a few hygiene checks (trailing whitespace, final
newline, YAML/TOML syntax, no files over 1 MB) on every commit:

```bash
uv tool install pre-commit
pre-commit install
pre-commit run --all-files        # optional: check the whole tree once
```

## Code standards

- Numpy-style docstrings, each with a short `.. code-block:: python` example of a call.
- Type annotations on every function and method signature (prefer `typing` and `collections.abc`).
- Comments explain intent above non-trivial blocks. Where v0 behaviour is deliberately kept, cite
  the issue ID, for example `# v0 quirk A1-02: first row consumed as header; preserved`.
- Library code does not `print` (use `logging.getLogger(__name__)`), call `plt.show()`, change global
  matplotlib `rcParams`, hard-code paths (use `aunr_sma.config.data_dir()` or an argument) or write
  to the working directory. Keep computation, I/O and plotting apart.

## Branches and pull requests

- `main` holds released code: it only moves when a release is made, and each release is a tag on it.
- `dev` is the integration branch.
- Work on a feature branch created from `dev`, and open the pull request **into `dev`**.
- `dev` is merged into `main` only to make a release ([docs/releasing.md](docs/releasing.md)).

Fill in the pull request template: say which verification checks ran, list any known-issue IDs the
change touches, and add a line to `CHANGELOG.md` under `[Unreleased]` (or apply the label
`skip-changelog`). Labels such as `bug`, `enhancement` or `reproducibility` sort the pull request
into the release notes.

## The no-behaviour-change policy

Anything that can change a published result is out of bounds for ordinary changes: fitted
parameters, routing and accept/reject decisions, overlap values, sample sets, tables and figures.
This includes behaviour that looks wrong.

- If you find a bug or quirk that affects published results, **do not fix it**. Log it in
  [KNOWN_ISSUES.md](KNOWN_ISSUES.md) with an ID, its location, a description and its impact on the
  paper.
- A behaviour that is clearly accidental and never reached by a paper path (for example, a crash on
  an input no figure uses) may be turned into a clear error message; log that too.
- Refactors must show they changed nothing. [docs/verification.md](docs/verification.md) describes
  the checks (stored-result comparisons, v0-versus-v1 runs in the same environment, re-fits).
- The original code stays available, unchanged, at tag
  [v0.0.0](https://github.com/smglsn12/AuNR-SMA/releases/tag/v0.0.0).
