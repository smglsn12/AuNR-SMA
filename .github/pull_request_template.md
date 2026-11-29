<!-- Title: `type(optional-scope)!: description`, with type feat, fix, docs, chore, refactor, test,
ci, build, perf, style or revert (CONTRIBUTING.md, "Pull request titles"). Open a feat or fix
pull request as a draft: marking it ready for review runs the reproduction workflow (about an
hour). The release PR is `chore: release vX.Y.Z`. -->

## Summary

<!-- What changes and why. Target `dev` unless this is a release PR (`dev` -> `main`). -->

## Verification

<!-- Which checks ran, on which inputs, with what result. Tiers are defined in docs/verification.md. -->

- [ ] Unit tests (no data): `uv run pytest`
- [ ] Paper-reproduction suite, if this touches numerical code: `uv run pytest verification`
      (needs the dataset). A deliberate change to results must be recorded in CHANGELOG.md and
      docs/known_issues.md, with the golden values it changes.
- [ ] T1 (stored results) / T2 (v0 vs v1, same environment) / T3 (re-fits) / T4 (ML): <!-- say which, or "not applicable" -->

## Known issues

<!-- IDs from docs/known_issues.md that this PR touches or adds, or "none". Behavior that affects
published results is logged there, not changed. -->

## Checklist

- [ ] `uv run ruff check` and `uv run ruff format --check` pass
- [ ] Tests added or updated
- [ ] `CHANGELOG.md` entry under `[Unreleased]` (or label `skip-changelog`)
- [ ] Docs updated (README, `docs/`, docstrings)
