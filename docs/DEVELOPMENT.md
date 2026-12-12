# Development

Use the [root README](../README.md) to get running, the [project map](CONTENTS.md) to understand the part you are changing, and the [GitHub issues](https://github.com/imharrisonking/canopy/issues) for work that is planned or underway. The manual explains decisions that will still matter after the issue closes.

## Where a change belongs

- Put reusable operations such as manifest creation, mask generation, evaluation, and plotting in [`src/canopy/`](../src/canopy/). Put Dagster assets, jobs, and provider backends in [`src/workflows/`](../src/workflows/). Add a new module when there is an operation to put in it.
- Use [`notebooks/`](../notebooks/README.md) to explore and explain results. Promote useful notebook logic into the package when it needs to be reproduced or tested.
- Keep published outputs traceable: a result should identify its data split, settings, and the run or checkpoint that produced it. Keep large generated files and downloaded datasets outside Git.
- Follow the branch, commit, and release conventions in [AGENTS.md](../AGENTS.md). Release PRs record version changes; an issue records the reasoning behind the work.

## Worktree lifecycle

Create linked worktrees under the root checkout's ignored `.worktrees/` directory, following the [worktree conventions in `AGENTS.md`](../AGENTS.md). After the PR for a worktree has merged, check its Git status and preserve or move any ignored local datasets, checkpoints, or run outputs that are still needed **before** removing the checkout with `git worktree remove <path>`; removal deletes those local files with the worktree. Then remove the merged local branch if it remains, unless it is the active branch or is needed elsewhere. Never use broad cleanup commands to remove worktrees or their data.

## Keep the map useful

Update the relevant manual page alongside the code when you change what a term means, what a stage promises, or how to judge the output. For example, adding a new mask class changes the footprint page; altering how tiles are held out changes the testing page. A helper rename that changes none of those things usually needs no manual edit.

Keep shared rules in the root guide and record directory-specific rules in a nested `AGENTS.md` only when they add something useful. Use a nearby README for human orientation. Link to existing explanations when they apply.

## PR review evidence

When a change produces meaningful visual or quantitative outputs, include a concise review comment on its PR with screenshots or plots of the key results. Examples include a data-preparation split map and label gallery, training curves and evaluation metrics, or inference overlays. Skip this when the change has no useful visual evidence to show.

Caption each output with what it shows and what to inspect. Include enough context to interpret and reproduce it, such as the command, dataset snapshot and split, or run/config/checkpoint identifier. Call out limitations—for example, when a figure comes from the tiny smoke fixture rather than a benchmark-scale run. Treat screenshots as a review aid, not a replacement for tests or reproducible outputs; keep full generated artifacts in their normal run or data locations rather than committing them to Git.

## Python style

### Function names

- Name functions for the action they perform and the thing they act on. Prefer `_read_geojson_crs` to `_geojson_crs`, `find_tile_pairs` to `find_pairs`, and `write_footprint_mask` to `write_mask`. Make side effects visible with verbs such as `read`, `write`, or `append` where they help the caller.
- Reserve a leading underscore for helpers used only inside their own module. Give functions called by other modules a clear public name in their defining module.

### Python types and defaults

- Do not use `Any` in annotations. Describe known record shapes with `TypedDict` or dataclasses and use concrete types for third-party objects. For unchecked inputs, use `object` and narrow it with validation before relying on its shape.
- Prefer `Enum` / `StrEnum` (defined at the top of the defining module) over bare `str` or repeated string literals for closed sets of options such as compute backends, device types, actions, or dataset splits.
- Define default values as named module-level `UPPER_CASE` constants at the top of the file rather than inline string, numeric, or path literals in function signatures, configs, or classes. Give arguments defaults when omission has a useful meaning for the caller, share policy defaults across callers such as the CLI and workflows, and require already-resolved inputs in internal functions.
- Use `TypedDict` for records that are already dictionaries at runtime, such as JSON manifests. Use dataclasses for in-memory objects with named attributes, such as paired tile paths and raster metadata.
- Keep `__init__.py` thin (a docstring and optional public re-exports); put protocols, dataclasses, and implementations in named modules.

## Python docstrings

Write useful docstrings for public functions, classes, and modules. Follow the [Sphinx Google-style example](https://www.sphinx-doc.org/en/master/usage/extensions/example_google.html), with PEP 484 annotations as the source of parameter, attribute, and return types. **Do not repeat types in the docstring** when they are present in annotations.

Start with a concise summary. Add a longer description when it clarifies behavior, assumptions, side effects, or important edge cases. Use `Args`, `Returns`, `Yields`, and `Raises` sections as applicable. Describe what each value means rather than restating its name or signature. For classes, document the class purpose and meaningful public attributes; document methods separately when their behavior is not self-evident.

```python
from collections.abc import Sequence
from pathlib import Path


def select_tile_paths(
    paths: Sequence[Path], *, max_tiles: int | None = None
) -> list[Path]:
    """Select a deterministic subset of tile paths.

    Preserve the input order when selecting a limited subset. If no limit is
    provided, return every path.

    Args:
        paths: Candidate tile paths in their established order.
        max_tiles: Maximum number of paths to return, or ``None`` for all.

    Returns:
        The selected paths in input order.

    Raises:
        ValueError: If the limit is less than one.
    """
    ...
```

```python
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TileSource:
    """A raster tile paired with its source building annotations.

    Attributes:
        tile_id: Stable image identifier used to pair the source files.
        image_path: Path to the source RGB GeoTIFF.
        labels_path: Path to the source building GeoJSON.
    """

    tile_id: str
    image_path: Path
    labels_path: Path
```
