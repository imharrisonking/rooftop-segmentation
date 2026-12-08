# Canopy

Canopy is a building footprint segmentation project with a roadmap for area-based solar PV screening. The next phase uses [SpaceNet 2 for footprint segmentation](https://github.com/imharrisonking/canopy/issues/2), followed by a [solar PV screening pilot](https://github.com/imharrisonking/canopy/issues/9).

The original rooftop experiment fine-tuned a ResNet34-backed U-Net on an AWS EC2 GPU using PyTorch and fastai, with progressive resizing and weighted focal loss. This repository includes the original notebooks and 82 manually annotated image tiles from Limehouse, London.

## Export binary rooftop labels

From the repository root, using Python 3.9 or newer:

```sh
python -m pip install Pillow
python export_roof_masks.py data/masks/s1024_z19/train data/images/s1024_z19/train data/binary-roof-masks
```

The exporter pairs each LabelMe JSON file with its source PNG and checks the image dimensions. It draws the `roof` polygons in the original pixel grid, producing 82 single-channel 1024 × 1024 PNGs (`0` for background, `255` for roof). Three masks have no `roof` polygons. The `edge` and `facade` annotations are excluded from this binary task. The exporter needs no map API calls or GPU. This is a semantic segmentation dataset: touching roofs may merge in the mask.

The committed annotations are all in the historical `train` folder; the repository does not contain a labelled validation set for these tiles. Before reporting model scores, hold out a geographically distinct area and check annotation coverage and visual alignment.

## Original experiments

- [`preprocessing.ipynb`](preprocessing.ipynb) downloads OpenStreetMap footprints and matches them to satellite tiles. It experiments with shifting footprints to match Canny-derived image contours and saves diagnostic overlays. The [OpenStreetMap reference image](public/Limehouse_OSM_Screenshot.png) shows the study area.
- [`training.ipynb`](training.ipynb) records a separate four-class pixel segmentation run (background, footprint, boundary and contact) on 256 × 256 inputs. It expects a dataset that the current preprocessing notebook does not produce. The binary masks above are for a new baseline and are not drop-in inputs for that notebook.

### What the alignment experiment showed

- The saved Canny overlay for tile `262087_174314_19` captures road markings, kerbs and roof features alongside actual building outlines. The translation result for `262094_174323_19` hits the search limit on the vertical axis and still visibly misses some roofs. A single shift per tile cannot account for all differences between mapped ground footprints and visible rooftops.
- The alignment loss subtracts two `uint8` masks before taking the absolute value. Negative differences wrap around, so mismatches in opposite directions receive different penalties. The affine code also derives pixel coordinates from geographic bounds even though the satellite tiles use a Web Mercator grid; its width and height arguments are reversed, which square tiles hide. A future geospatial baseline should use the imagery's CRS and affine transform directly.
- The training notebook counts class frequencies by each value's position in the unique-values array rather than by class ID, so absent classes can misattribute pixel counts. Its reported accuracy excludes background targets and therefore does not measure false positives on background. Use foreground IoU and Dice on a spatial holdout for the next comparison.
