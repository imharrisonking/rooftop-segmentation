# Training and evaluation

Use the [root workflow guide](../README.md#train-and-evaluate-the-spacenet-2-baseline) for setup and commands, [experiment configs](../configs/experiments/README.md) for settings, and [cloud training](CLOUD_TRAINING.md) for Modal operation and recorded runs. Dagster orchestration and the `packages/` workspace are planned in [issue #22](https://github.com/imharrisonking/canopy/issues/22), not implemented yet.

## The workflow and split responsibilities

```mermaid
flowchart LR
    prepare["Prepare and review snapshot"] --> train["Train on training tiles"]
    train --> select["Select checkpoint on validation IoU"]
    select --> review["Evaluate validation and review predictions"]
    review --> freeze["Freeze checkpoint and threshold"]
    freeze --> test["Evaluate held-out test"]
```

- **Training** updates model weights. Joint geometric augmentation applies only here.
- **Validation** measures progress and selects `best_model.pt` by highest foreground IoU; validation loss breaks ties. Tune settings and the foreground probability threshold using validation, not test.
- **Test** is the final held-out comparison after selection. Do not adjust this baseline based on test errors and still describe its test result as untouched evidence. Later model comparisons should follow a predefined evaluation protocol rather than repeatedly tuning on test.

Blocks are assigned as groups and stratified by mean annotation count per tile. The current baseline uses 1 km blocks, with tiles assigned by their bounding-box centers. There is no separation buffer: neighbors and buildings crossing split boundaries can remain correlated. This tests held-out neighborhoods within Paris, **not unseen countries or cities**. Annotation counts approximate density; they do not guarantee matched land-use distributions or equal tile counts.

## What the metrics mean

All foreground scores count **observed pixels**, not individual buildings. Nodata is excluded. Counts are summed over the entire selected split before computing ratios (micro aggregation), rather than averaging per-tile scores.

- **TP:** reference building pixels predicted as building.
- **FP:** reference background pixels incorrectly predicted as building.
- **FN:** reference building pixels missed by the model.

| Metric | Formula | Interpretation |
| --- | --- | --- |
| Foreground IoU | `TP / (TP + FP + FN)` | Overlap relative to the union of predicted and reference building pixels. Primary checkpoint-selection metric; higher is better. |
| Precision | `TP / (TP + FP)` | How much predicted building area is correct. Low precision means excess predicted area. |
| Recall | `TP / (TP + FN)` | How much reference building area is recovered. Low recall means missed area. |
| Dice / pixel F1 | `2 TP / (2 TP + FP + FN)` | Another overlap measure. It is related to IoU, not independent evidence: `Dice = 2 IoU / (1 + IoU)`. |
| Weighted BCE loss | Mean positive-weighted binary cross entropy over observed pixels | Optimization objective based on probabilities, not just thresholded masks. Lower is better for identical settings/data; it is not an accuracy percentage. |

For example, `TP=60, FP=20, FN=40` gives IoU 0.50, precision 0.75, recall 0.60 and Dice 0.667. Predicting extra area increases false positives; predicting too little increases false negatives.

The current implementation returns 1.0 when an individual metric's denominator is zero. Correctly predicted empty tiles add no foreground counts and do **not** raise micro IoU; false-positive predictions on empty tiles do hurt it. Pixel accuracy is deliberately not the headline score because background dominates many satellite tiles.

The baseline uses positive weight 10 and threshold 0.5. Positive weighting penalizes missed foreground more strongly in the loss; the resulting model can favor recall at the cost of precision. A lower loss need not mean higher thresholded IoU. Neither pixel IoU nor Dice measures individual-building separation or polygon quality.

## Recorded Paris baseline

These are saved results, not targets or guarantees:

| Split | Tiles | IoU | Dice | Precision | Recall | Weighted BCE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation | 200 | 0.5099 | 0.6754 | 0.5740 | 0.8201 | 0.5020 |
| Test | 146 | 0.4744 | 0.6435 | 0.5475 | 0.7805 | 0.5977 |

Provenance: `AOI_3_Paris`, PS-RGB, 650 × 650 inputs, snapshot `a8145f16dfbe754a38c25f5c2a88638acb40512d71bff4fc12f467132089c05b`, source revision `e97b1e4`, seed 42. Run `modal-paris-full-1km-baseline/20261211T111516.687867Z-spacenet2-unet-baseline` trained for 30 epochs and selected **epoch 28**, threshold 0.5. There are 802 training tiles, 46 training blocks, 10 validation blocks and 10 test blocks. Scores from earlier runs with different splits are not controlled improvement comparisons.

### Training curves

![Paris baseline training loss and validation foreground metrics](images/paris-1km-training-curves.png)

Source: `runs/modal-paris-full-1km-results/training-curves.png`, same run and snapshot above. Training loss trends downward, but validation scores fluctuate substantially. Epoch 28, not the last epoch, supplies the selected weights. This graph alone does not establish whether the instability comes from optimization, normalization, or geographic variation; diagnose before changing the model. Train/validation loss differences also reflect different data and training augmentation, not just overfitting.

### Spatial split

![Paris baseline 1 km density-stratified split with RGB imagery](images/paris-1km-split-map.jpg)

Source: `data/spacenet/prepared/paris-full-1km/previews/split-map-satellite.png`, resized for documentation. Green, amber and red indicate training, validation and test block membership. The displayed covered area sums transformed tile bounding-box areas; it is not an exact union of valid imagery pixels. Split-block area (1 km²) is not individual image-tile area.

### Prediction examples

![Four validation examples from the Paris baseline](images/paris-1km-validation-examples.jpg)

Source: first four rows of `runs/modal-paris-full-1km-results/validation/prediction-gallery.png`, gallery seed 42: `AOI_3_Paris_img1193`, `AOI_3_Paris_img1239`, `AOI_3_Paris_img1308`, `AOI_3_Paris_img1354`. This is an excerpt, not a representative score summary. Columns show RGB, reference, prediction and error overlay: **green = TP, red = FP, blue = FN**. Inspect excess area, missed roofs and merged buildings. The source gallery's 12 foreground + 4 empty controls are deliberately balanced for inspection; metrics still cover every split tile.

Images contain SpaceNet 2 Paris imagery and annotations, CC BY-SA 4.0; see [fixture provenance](../tests/fixtures/spacenet2/paris-tiny/README.md) and [SpaceNet](https://spacenet.ai/spacenet-buildings-dataset-v2/). Documentation JPEGs are resized/cropped derivatives. Full datasets, checkpoints and galleries stay out of Git; only these selected review figures are tracked.

## Inspecting outputs without oversized images

New evaluations automatically write:

- `metrics.json`: full-split metrics, checkpoint/snapshot provenance, selected gallery IDs and seed.
- `prediction-gallery.png`: detailed image for local inspection.
- `prediction-gallery-preview-01.jpg`, `prediction-gallery-preview-02.jpg`, etc.: JPEG preview pages, at most four tiles per page and 1200 × 2000 pixels per image, preserving aspect ratio.

Use the JPEG pages for quick sharing; zoom the detailed 160-DPI PNG locally for boundaries and tile IDs. More examples add preview pages rather than squeezing all panels into one image. DPI describes figure rendering density; pixel dimensions determine screen size and detail. Preview resizing is a rendering concern in `canopy.visualisation.training`, not an extra orchestration stage, and never changes inference resolution or metrics. Existing saved PNGs can be resized locally without rerunning training or test inference.

Other run artifacts: `run.json` (provenance), `resolved-config.json` and `source-config.toml` (settings), `history.jsonl` (epochs), `best_model.json` (selection), `best_model.pt` (selected weights), and `latest_checkpoint.pt` (model, optimizer and resume state). Checkpoint persistence alone is not proof of successful interruption/resume; the CPU smoke suite explicitly exercises resume.
