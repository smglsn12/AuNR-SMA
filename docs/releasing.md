# Releasing AuNR-SMA

Releases are cut from `main`. Day-to-day work goes into `dev` (see
[CONTRIBUTING.md](../CONTRIBUTING.md)); a release merges `dev` into `main` and tags the merge commit.
Pushing the tag runs [`.github/workflows/release.yml`](../.github/workflows/release.yml), which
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
   - Run the reproduction suite, which needs the dataset (`AUNR_SMA_DATA=... uv run pytest
     verification`, or the manual "Verify v1 reproduction" workflow). If the release deliberately
     changes results, the suite is expected to fail: record the change in `CHANGELOG.md` and
     `KNOWN_ISSUES.md` and update the affected golden values ([verification.md](verification.md)).

2. **Open a pull request from `dev` into `main`** with the label `release`. Wait for CI to pass and
   for review.

3. **Merge it with a merge commit** (not squash or rebase), so `main` and `dev` keep a shared history.

4. **Tag the merge commit** with an annotated, signed tag and push it:

   ```bash
   git switch main
   git pull --ff-only
   git tag -s vX.Y.Z -m "AuNR-SMA vX.Y.Z"
   git tag -v vX.Y.Z                  # check the signature
   git push origin vX.Y.Z
   ```

5. **The release workflow** then
   - fails unless the tag equals `v` + the version in `pyproject.toml`;
   - builds the sdist and wheel with `uv build`;
   - extracts the `## [X.Y.Z]` section of `CHANGELOG.md` (and fails if it is missing or empty);
   - creates the GitHub Release with those notes and the files in `dist/` attached.

   Check the release page once the workflow finishes.

6. **Bring `dev` level with `main`** so the next release starts clean:

   ```bash
   git switch dev
   git pull --ff-only
   git merge --ff-only main
   git push origin dev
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

| Label | Colour | Description |
|---|---|---|
| `breaking` | `b60205` | Changes the public API or a documented behaviour |
| `enhancement` | `a2eeef` | New feature or request |
| `bug` | `d73a4a` | Something isn't working |
| `reproducibility` | `5319e7` | Affects agreement with v0 or the published results |
| `documentation` | `0075ca` | Improvements or additions to documentation |
| `infrastructure` | `fbca04` | CI, packaging, tooling or release process |
| `data` | `0e8a16` | Dataset, download script or data manifest |
| `skip-changelog` | `ededed` | Leave out of the release notes |
| `release` | `1d76db` | Release pull request from dev into main |

```bash
gh label create breaking        --force --color b60205 --description "Changes the public API or a documented behaviour"
gh label create enhancement     --force --color a2eeef --description "New feature or request"
gh label create bug             --force --color d73a4a --description "Something isn't working"
gh label create reproducibility --force --color 5319e7 --description "Affects agreement with v0 or the published results"
gh label create documentation   --force --color 0075ca --description "Improvements or additions to documentation"
gh label create infrastructure  --force --color fbca04 --description "CI, packaging, tooling or release process"
gh label create data            --force --color 0e8a16 --description "Dataset, download script or data manifest"
gh label create skip-changelog  --force --color ededed --description "Leave out of the release notes"
gh label create release         --force --color 1d76db --description "Release pull request from dev into main"
```
