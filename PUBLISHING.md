# Releasing a new version

Each GitHub release is archived by Zenodo (new DOI) and uploaded to PyPI by
the workflow `.github/workflows/publish.yml`.

## One-time setup of PyPI trusted publishing

1. Create an account at <https://pypi.org> and enable two-factor authentication.
2. Go to <https://pypi.org/manage/account/publishing/> and add a *pending
   publisher* (GitHub) with:
   - PyPI project name: `sphalde`
   - Owner: `MrPI07`
   - Repository name: `sphalde`
   - Workflow name: `publish.yml`
   - Environment name: `pypi`
3. On GitHub, *Settings → Environments → New environment* named `pypi`
   (optionally restricted to protected tags or to required reviewers).

No API token is stored in the repository: PyPI trusts the workflow itself.

## Each release

1. Update the version in `pyproject.toml`, `sphalde/__init__.py`,
   `CITATION.cff` and `.zenodo.json`, and add an entry to `CHANGELOG.md`.
2. Check locally:
   ```bash
   python -m pytest -q
   python -m build && python -m twine check dist/*
   ```
3. Commit, push and wait for the `tests` workflow to pass.
4. Create the GitHub release with tag `vX.Y.Z`. The `publish` workflow uploads
   the package to PyPI, and Zenodo archives the release.
5. Add the new Zenodo DOI to `CITATION.cff` (commit and push; no new release
   needed).
