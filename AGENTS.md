# Canopy contributor guide

## Project manual

- Start at [docs/CONTENTS.md](docs/CONTENTS.md). Read the project-wide and domain pages relevant to the change, then any `AGENTS.md` files along the path you are editing.
- Update the affected manual page in the same change when code changes a domain concept, an assumption, a boundary between stages, or how work is validated. Keep planned behaviour clearly labelled. Update `docs/CONTENTS.md` when a manual page is added, moved or removed.
- Add a nested `AGENTS.md` when a directory needs rules beyond its parent guide, and a local `README.md` when readers need orientation or entry points. Nested guides inherit parent rules; link to the canonical manual instead of repeating it.

## Build and validate

- Use Python 3.15 (see `.python-version`) and uv 0.13 or newer. Run `uv sync --locked` from the repository root.
- Run `./scripts/checks.sh` and `uv build` before opening a PR. The script uses the locked uv environment for Ruff formatting, Ruff linting and the test suite. The package smoke test must work without SpaceNet downloads or a GPU.
- Enable the tracked pre-commit hook once per clone with `git config --local core.hooksPath .githooks`. The hook and `.github/workflows/checks.yml` both run `./scripts/checks.sh`; keep that script as the shared check entry point.
- Install the optional notebook tools with `uv sync --locked --extra notebooks` and launch with `uv run --locked --extra notebooks jupyter lab`.

## Project layout

- Put reusable code under `src/canopy/` and tests under `tests/`. Add runtime dependencies and command entry points when the corresponding features land. Keep dependency changes and `uv.lock` together.
- Keep development notebooks outside the package; see [the notebook guide](notebooks/AGENTS.md). Keep downloaded datasets, model checkpoints and run outputs out of Git.

## Branches, commits and versions

- Name branches `<type>/<issue-number>-<kebab-case-description>`, for example `feat/8-package-setup`, `bugfix/12-fix-mask-alignment` or `refactor/15-simplify-tile-loading`. Choose the prefix according to the change; branch names do not by themselves determine release versions.
- Follow [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/): `<type>(<optional-scope>): <description>`. Use `feat` for features, `fix` for bug fixes and types such as `refactor`, `docs`, `test`, `build` or `chore` for other work. Use `fix` in commit messages even when the branch prefix is `bugfix`. Mark breaking changes with `!` or a `BREAKING CHANGE:` footer.
- Follow [Semantic Versioning](https://semver.org/) for the package. Keep the version in `pyproject.toml`; start at `0.1.0` during initial development. For stable releases, increment MAJOR for incompatible public API changes, MINOR for backward-compatible features and PATCH for backward-compatible fixes. During `0.y.z`, use minor bumps for breaking changes or features and patch bumps for compatible fixes. Tag releases `vMAJOR.MINOR.PATCH`.
- Let Release Please update the changelog, package version, lockfile version and release manifest. Review its release PR and run `uv lock --check` before merging. If squash-merging feature work, use a Conventional Commit title so Release Please can classify the change.
