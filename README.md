# Canopy

Canopy is a building footprint segmentation project with a roadmap for area-based solar PV screening. The next phase uses [SpaceNet 2 for footprint segmentation](https://github.com/imharrisonking/canopy/issues/2), followed by a [solar PV screening pilot](https://github.com/imharrisonking/canopy/issues/9).

The original rooftop experiment fine-tuned a ResNet34-backed U-Net on an AWS EC2 GPU using PyTorch and fastai, with progressive resizing and weighted focal loss. This repository includes the original notebooks and 82 manually annotated image tiles from Limehouse, London.

See the [project manual](docs/CONTENTS.md) for how the domains fit together, how results are validated, and where to work next.

## Development setup

Use uv 0.13 or newer. The project uses Python 3.15; uv can install it if needed.

```sh
uv python install 3.15
uv sync --locked
uv run --locked python -c 'import canopy'
uv run --locked ruff format --check .
uv run --locked ruff check .
uv run --locked pytest tests
uv build
```

The Python distribution is `canopy-geo` because `canopy` is already taken on PyPI. In Python, use `import canopy`.

- `src/canopy/`: reusable data preparation, training, evaluation and visualisation code as those features are implemented.
- `tests/`: package and workflow tests. The current smoke test needs no dataset or GPU.
- `notebooks/`: interactive development notebooks that import the same package code as the CLI. The original experiment is in `notebooks/legacy/`.

Enable the repository's pre-commit hook once per clone:

```sh
git config --local core.hooksPath .githooks
```

The hook checks the working tree with Ruff formatting and linting, then runs pytest. GitHub Actions shows the same three checks as named steps on pull requests to `main` and pushes to `main`. Ruff leaves the historical notebooks in `notebooks/legacy/` untouched.

For interactive notebook work, launch JupyterLab from the repository root:

```sh
uv sync --locked --extra notebooks
uv run --locked --extra notebooks jupyter lab
```

## Releases

[Release Please](https://github.com/googleapis/release-please) reads Conventional Commits on `main` and opens or updates a release PR with the changelog and version changes. Review and merge that PR to publish a `vMAJOR.MINOR.PATCH` tag and a [GitHub Release](https://github.com/imharrisonking/canopy/releases). This workflow publishes to GitHub only.

The workflow uses the repository's built-in token. GitHub's **Allow GitHub Actions to create and approve pull requests** setting must be enabled under **Settings → Actions → General** for it to open release PRs.

## Export binary rooftop labels (Limehouse experiment)

From the repository root, using Python 3.9 or newer:

```sh
python -m pip install Pillow
python export_roof_masks.py data/masks/s1024_z19/train data/images/s1024_z19/train data/binary-roof-masks
```

The exporter pairs each LabelMe JSON file with its source PNG and checks the image dimensions. It draws the `roof` polygons in the original pixel grid, producing 82 single-channel 1024 × 1024 PNGs (`0` for background, `255` for roof). Three masks have no `roof` polygons. The `edge` and `facade` annotations are excluded from this binary task. The exporter needs no map API calls or GPU. This is a semantic segmentation dataset: touching roofs may merge in the mask.

The committed annotations are all in the historical `train` folder; the repository does not contain a labelled validation set for these tiles. Before reporting model scores, hold out a geographically distinct area and check annotation coverage and visual alignment.

## Original experiments

The original notebooks and their environment files are preserved in [`notebooks/legacy/`](notebooks/legacy/). Those environment files describe the historical experiment. The notebooks are kept for reference and were not ported to Python 3.15. Their code assumes the notebook kernel's working directory is the repository root.

- [`preprocessing.ipynb`](notebooks/legacy/preprocessing.ipynb) downloads OpenStreetMap footprints and matches them to satellite tiles. It experiments with shifting footprints to match Canny-derived image contours and saves diagnostic overlays. The [OpenStreetMap reference image](public/Limehouse_OSM_Screenshot.png) shows the study area.
- [`training.ipynb`](notebooks/legacy/training.ipynb) records a separate four-class pixel segmentation run (background, footprint, boundary and contact) on 256 × 256 inputs. It expects a dataset that the current preprocessing notebook does not produce. The binary masks above are not drop-in inputs for that notebook.

### What the alignment experiment showed

- The saved Canny overlay for tile `262087_174314_19` captures road markings, kerbs and roof features alongside actual building outlines. The translation result for `262094_174323_19` hits the search limit on the vertical axis and still visibly misses some roofs. A single shift per tile cannot account for all differences between mapped ground footprints and visible rooftops.
- The alignment loss subtracts two `uint8` masks before taking the absolute value. Negative differences wrap around, so mismatches in opposite directions receive different penalties. The affine code also derives pixel coordinates from geographic bounds even though the satellite tiles use a Web Mercator grid; its width and height arguments are reversed, which square tiles hide. A future geospatial baseline should use the imagery's CRS and affine transform directly.
- The training notebook counts class frequencies by each value's position in the unique-values array rather than by class ID, so absent classes can misattribute pixel counts. Its reported accuracy excludes background targets and therefore does not measure false positives on background. Use foreground IoU and Dice on a spatial holdout for the next comparison.
