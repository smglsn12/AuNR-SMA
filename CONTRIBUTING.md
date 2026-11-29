# Contributing to AuNR-SMA

AuNR-SMA accompanies a published article, so the first rule is that **changes must not alter
published results** (see [below](#the-no-behavior-change-policy)).

## Development setup

Install [uv](https://docs.astral.sh/uv/), then:

```bash
git clone https://github.com/smglsn12/AuNR-SMA.git
cd AuNR-SMA
uv sync            # creates .venv with the package (editable) and the dev tools, from uv.lock
```

Run every command through `uv run` (for example `uv run pytest`); there is no need to activate the
environment. To add a dependency, use `uv add <package>` (or `uv add --dev <package>` for a tool)
and commit the updated `uv.lock`. CI installs with `uv sync --locked` and fails if the lock file is
stale.

## Tests

There are two test suites with different purposes:

```bash
uv run pytest                     # unit tests (tests/): self-contained, no dataset needed
uv run pytest verification        # paper-reproduction suite (verification/tests/): needs the dataset
```

- **Unit tests** (`tests/`) check the code's logic on small synthetic inputs. CI runs them on every
  push and pull request, on every supported Python version.
- **The paper-reproduction suite** (`verification/`) shows that v1.0.0 gives the same numbers as the
  v0 manuscript code and the published results: golden values recorded from v0's notebooks, re-fits
  of stored spectra, Table S2, and the v0-vs-v1 equivalence harness. It reads the dataset (get it
  with `uv run scripts/download_data.py`, or point `AUNR_SMA_DATA` at a copy) and stops with an
  error if the dataset is missing. On GitHub, the **Verify v1 reproduction** workflow runs it once
  for every `feat` or `fix` pull request, when the pull request is marked ready for review (see
  [below](#pull-request-titles)), and it can also be started by hand. See
  [docs/verification.md](docs/verification.md).

A change that deliberately alters results, such as fixing a behavior listed in
[docs/known_issues.md](docs/known_issues.md), is expected to make the reproduction suite fail. In that case,
record the change and its effect on the published numbers in `CHANGELOG.md` and `docs/known_issues.md`,
and update or retire the affected checks in the same pull request.

When writing tests:

- Unit tests use small synthetic inputs and no data. Put them in `tests/<area>/test_*.py`; any small
  committed inputs go in `tests/fixtures/<area>/`.
- Checks against the dataset or against values recorded from v0 belong in
  `verification/tests/<area>/` (mark long ones `@pytest.mark.slow`). Store golden values as small
  JSON or CSV files under `verification/fixtures/<area>/`, each with a note of where the value came
  from (notebook and cell, or harness run).

## Lint and format

[Ruff](https://docs.astral.sh/ruff/) checks and formats the code; its settings are in
`pyproject.toml` (100-character lines, numpy-style docstrings).

```bash
uv run ruff check --fix
uv run ruff format
```

[pre-commit](https://pre-commit.com/) runs ruff and a few hygiene checks (trailing whitespace, final
newline, YAML/TOML syntax, no added files over 2 MB) on every commit:

```bash
uv tool install pre-commit
pre-commit install
pre-commit run --all-files        # optional: check the whole tree once
```

## Code standards

- Numpy-style docstrings, each with a short `.. code-block:: python` example of a call.
- Type annotations on every function and method signature (prefer `typing` and `collections.abc`).
- Comments explain intent above non-trivial blocks. Where v0 behavior is deliberately kept, cite
  the audit or issue ID, for example `# v0 quirk A1-02: first row consumed as header; preserved`.
- Library code does not `print` (use `logging.getLogger(__name__)`), call `plt.show()`, change global
  matplotlib `rcParams`, hard-code paths (use `aunr_sma.config.data_dir()` or an argument) or write
  to the working directory. Keep computation, I/O and plotting separate.

## Branches and pull requests

- `main` holds released code: it moves only when a release is made, and each release is a tag on it.
- `dev` is the integration branch.
- Work on a feature branch created from `dev`, and open the pull request **into `dev`**.
- `dev` is merged into `main` only to make a release ([docs/releasing.md](docs/releasing.md)).

Fill in the pull request template: say which verification checks ran, list any known-issue IDs the
change touches, and add a line to `CHANGELOG.md` under `[Unreleased]` (or apply the label
`skip-changelog`). Labels such as `bug`, `enhancement` or `reproducibility` sort the pull request
into the release notes.

### Pull request titles

Pull request titles follow [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/):
`type(optional-scope)!: description`, for example `feat(pipeline): apply the paper filters to new
spectra` or `fix: keep the input order in run_batch`. The scope is lower case, and `!` marks a
breaking change. The type is one of:

| Type | Use for |
|---|---|
| `feat` | a new feature or a change in what the package does |
| `fix` | a bug fix |
| `docs` | documentation only |
| `chore` | maintenance that changes no behavior, including the release pull request (`chore: release vX.Y.Z`) |
| `refactor` | a code change that neither fixes a bug nor adds a feature |
| `test` | tests only |
| `ci` | GitHub Actions workflows |
| `build` | packaging, dependencies and `uv.lock` |
| `perf` | a change that makes the code faster |
| `style` | formatting only |
| `revert` | the reversal of an earlier change |

The "PR title" workflow checks every pull request title and fails if it does not follow this form.
A `feat` or `fix` pull request also runs the **Verify v1 reproduction** workflow, which downloads
the 3.2 GB of the dataset the checks read and takes about an hour. It therefore runs once, not on
every commit: open the pull request as a draft and mark it ready for review when it is ready to
merge, which starts the run (a pull request opened as a non-draft starts it right away). To run it
again after further commits, convert the pull request back to a draft and mark it ready again; the
new run cancels any run in progress. Merge only once the workflow has passed.

## The no-behavior-change policy

Anything that can change a published result is out of bounds for ordinary changes: fitted
parameters, routing and accept/reject decisions, overlap values, sample sets, tables and figures.
This includes behavior that looks wrong.

- If you find a bug or quirk that affects published results, **do not fix it**. Log it in
  [docs/known_issues.md](docs/known_issues.md) with an ID, its location, a description and its impact on the
  paper.
- A behavior that is clearly accidental and never reached by a paper path (for example, a crash on
  an input no figure uses) may be turned into a clear error message; log that too.
- Refactors must show they changed nothing. [docs/verification.md](docs/verification.md) describes
  the checks (stored-result comparisons, v0-vs-v1 runs in the same environment, re-fits).
- The original code stays available, unchanged, at tag
  [v0.0.0](https://github.com/smglsn12/AuNR-SMA/releases/tag/v0.0.0).
