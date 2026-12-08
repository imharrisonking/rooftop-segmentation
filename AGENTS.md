# Canopy contributor guide

## Build and validate

- Use Python 3.15 (see `.python-version`) and uv 0.13 or newer. Run `uv sync --locked` from the repository root.
- Run `uv run --locked python -m unittest discover -s tests -v` and `uv build` before opening a PR. The package smoke test must work without SpaceNet downloads or a GPU.
- Install the optional notebook tools with `uv sync --locked --extra notebooks` and launch with `uv run --locked --extra notebooks jupyter lab`.

## Project layout

- Put reusable code under `src/canopy/` and tests under `tests/`. Add runtime dependencies and command entry points when the corresponding features land. Keep dependency changes and `uv.lock` together.
- Keep development notebooks under `notebooks/`, outside the package. Import data preparation and plotting functions from the package so notebook and CLI results use the same logic.
- Preserve the original Limehouse experiment and its environment files under `notebooks/legacy/`. Keep downloaded datasets, model checkpoints and run outputs out of Git.

## Branches, commits and versions

- Name branches `<type>/<issue-number>-<kebab-case-description>`, for example `feat/8-package-setup`, `bugfix/12-fix-mask-alignment` or `refactor/15-simplify-tile-loading`. Choose the prefix according to the change; branch names do not by themselves determine release versions.
- Follow [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/): `<type>(<optional-scope>): <description>`. Use `feat` for features, `fix` for bug fixes and types such as `refactor`, `docs`, `test`, `build` or `chore` for other work. Use `fix` in commit messages even when the branch prefix is `bugfix`. Mark breaking changes with `!` or a `BREAKING CHANGE:` footer.
- Follow [Semantic Versioning](https://semver.org/) for the package. Keep the version in `pyproject.toml`; start at `0.1.0` during initial development. For stable releases, increment MAJOR for incompatible public API changes, MINOR for backward-compatible features and PATCH for backward-compatible fixes. During `0.y.z`, use minor bumps for breaking changes or features and patch bumps for compatible fixes. Tag releases `vMAJOR.MINOR.PATCH`.
- Let Release Please update the changelog, package version, lockfile version and release manifest. Review its release PR and run `uv lock --check` before merging. If squash-merging feature work, use a Conventional Commit title so Release Please can classify the change.
