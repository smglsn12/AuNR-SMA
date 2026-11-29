# Releasing AuNR-SMA

Releases are cut from `main`. Day-to-day work goes into `dev` (see
[CONTRIBUTING.md](../CONTRIBUTING.md)); a release squashes `dev` into one commit on `main` and tags
it. Pushing the tag runs [`.github/workflows/release.yml`](../.github/workflows/release.yml), which
creates the GitHub Release. Nothing is published to PyPI.

## Procedure

1. **Prepare the release on `dev`** (through a normal pull request into `dev`):
   - Set the version. `uv version X.Y.Z` writes it to `pyproject.toml` and updates the package's own
     entry in `uv.lock`; commit both files.
   - In `CHANGELOG.md`, rename `## [Unreleased]` to `## [X.Y.Z] - YYYY-MM-DD`, add a new empty
     `## [Unreleased]` above it, and update the link references at the bottom:

     ```markdown
     [Unreleased]: https://github.com/smglsn12/AuNR-SMA/compare/vX.Y.Z...dev
     [X.Y.Z]: https://github.com/smglsn12/AuNR-SMA/compare/vPREVIOUS...vX.Y.Z
     ```

     The `## [X.Y.Z]` section becomes the release notes, so links in it must be absolute.
   - Make sure the reproduction suite passes on `dev`: run `AUNR_SMA_DATA=... uv run pytest
     verification` locally, or start the "Verify v1 reproduction" workflow by hand on `dev`. If the
     release deliberately changes results, the suite is expected to fail: record the change in `CHANGELOG.md` and `known_issues.md` and update the affected golden values
     ([verification.md](verification.md)).
   - Re-fit every stored fit behind a published number with the current code (T3, about
     50 minutes with 8 processes and 1.6 GB of memory each):

     ```bash
     AUNR_SMA_DATA=... uv run python verification/run_t3.py --out reports/t3 --sets all --workers 8
     ```

     `reports/t3/progress.log` must end with `FINISHED verdict=PASS`. A new miss is investigated
     before the release; if it is another knife-edge fit, add it to `KNOWN_MISSES` in
     `verification/run_t3.py` and to the T3 section of [verification.md](verification.md). Attach
     `t3_report.md` to the GitHub Release.

2. **Open a pull request from `dev` into `main`**, titled `chore: release vX.Y.Z` and labeled
   `release`. Wait for CI to pass and for review.

3. **Squash and merge it**, so each release is one commit on `main`. The commit title is the pull
   request title, `chore: release vX.Y.Z (#N)`.

4. **Wait for the reproduction run on `main`.** Landing in `main` starts the "Verify v1
   reproduction" workflow (about an hour). Tag the release only once it passes. If it fails, check
   the commits of the release one by one to find the change responsible; record an intended change
   (`CHANGELOG.md`, `known_issues.md`, golden values) or fix the bug, and release again.

5. **Tag the release commit** with an annotated, signed tag and push it:

   ```bash
   git switch main
   git pull --ff-only
   git tag -s vX.Y.Z -m "AuNR-SMA vX.Y.Z"
   git tag -v vX.Y.Z                  # check the signature
   git push origin vX.Y.Z
   ```

6. **The release workflow** then
   - fails unless the tag equals `v` + the version in `pyproject.toml`;
   - builds the sdist and wheel with `uv build`;
   - extracts the `## [X.Y.Z]` section of `CHANGELOG.md` (and fails if it is missing or empty);
   - creates the GitHub Release with those notes and the files in `dist/` attached.

   Check the release page once the workflow finishes.

7. **Reset `dev` to `main`** so the next release starts clean. After a squash merge the two
   branches no longer share the release commits, so `dev` is reset rather than merged:

   ```bash
   git switch dev
   git fetch origin
   git reset --hard origin/main
   git push --force-with-lease origin dev
   ```

### If the workflow fails

If the workflow fails before the GitHub Release exists (for example, a version mismatch or a
missing CHANGELOG section), fix the problem on `dev`, merge again, delete the tag and re-tag:

```bash
git push origin :refs/tags/vX.Y.Z
git tag -d vX.Y.Z
```

Once a release has been published, never move or delete its tag: make a new patch release instead.

## How v0.0.0 is preserved

`v0.0.0` is an annotated tag on commit `60e4eba`, the exact code submitted with the manuscript
([release page](https://github.com/smglsn12/AuNR-SMA/releases/tag/v0.0.0)). It must never be moved
or deleted. Code removed in v1 (dead fit variants and unused classes) remains available
there, and the README and CHANGELOG link to it. Protecting `v*` tags with a
repository ruleset (block updates and deletions) guards it against accidents.

## Labels

Pull request labels sort entries into GitHub's auto-generated release notes
([`.github/release.yml`](../.github/release.yml)) and mark release pull requests. Create them once
(`--force` updates a label that already exists, such as GitHub's default `bug`):

| Label | Color | Description |
|---|---|---|
| `breaking` | `b60205` | Changes the public API or a documented behavior |
| `enhancement` | `a2eeef` | New feature or request |
| `bug` | `d73a4a` | Something isn't working |
| `reproducibility` | `5319e7` | Affects agreement with v0 or the published results |
| `documentation` | `0075ca` | Improvements or additions to documentation |
| `infrastructure` | `fbca04` | CI, packaging, tooling or release process |
| `data` | `0e8a16` | Dataset, download script or data manifest |
| `skip-changelog` | `ededed` | Leave out of the release notes |
| `release` | `1d76db` | Release pull request from dev into main |

```bash
gh label create breaking        --force --color b60205 --description "Changes the public API or a documented behavior"
gh label create enhancement     --force --color a2eeef --description "New feature or request"
gh label create bug             --force --color d73a4a --description "Something isn't working"
gh label create reproducibility --force --color 5319e7 --description "Affects agreement with v0 or the published results"
gh label create documentation   --force --color 0075ca --description "Improvements or additions to documentation"
gh label create infrastructure  --force --color fbca04 --description "CI, packaging, tooling or release process"
gh label create data            --force --color 0e8a16 --description "Dataset, download script or data manifest"
gh label create skip-changelog  --force --color ededed --description "Leave out of the release notes"
gh label create release         --force --color 1d76db --description "Release pull request from dev into main"
```
