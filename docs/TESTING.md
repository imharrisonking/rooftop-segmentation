# Testing and evidence

The fast suite verifies package import and runs a real SpaceNet 2 Paris smoke test from the attributed fixture in `tests/fixtures/spacenet2/`. CI and local runs use the same checksum-pinned image/label pairs without downloading data. Do not replace real geospatial end-to-end coverage with invented image/label fixtures. Use small pure-logic unit checks only where real inputs cannot exercise the behavior safely or deterministically, and document why.

The pre-commit hook and GitHub Checks workflow run Ruff formatting, Ruff linting and pytest with the optional `training` extra. Each check is visible by name in CI. Ruff checks need no dataset or GPU; pytest uses the small real SpaceNet subset, a one-epoch CPU training smoke test, and an import-only Modal adapter check without requiring Modal credentials. Hardware-dependent measurements belong in the experiment workflows below.

| Question | Useful evidence |
| --- | --- |
| Do the masks line up? | Run the real SpaceNet smoke test and inspect image/mask/overlay galleries. The pinned sample includes real polygons with an explicit OGC:CRS84 declaration, EPSG:4326 RGB GeoTIFFs, known building counts, and expected rasterized foreground-pixel counts. |
| Are the splits independent? | Check that each projected grid block occurs in exactly one split, with blocks stratified by building density across train, validation, and test. Inspect both the coordinate split map and its RGB-backed view to review the geography before training. |
| Does the training path work end to end? | Run the real-data CPU smoke test. Verify it reads the manifest, excludes nodata from loss, writes distinct best and resume checkpoints, reloads the best weights for validation, and saves the metrics report and prediction gallery. The four-tile scores are mechanics evidence only, not a model-quality result. |
| Does the model generalise? | Choose checkpoints and thresholds on validation. Use the frozen test split for final comparisons. Rank by foreground IoU; show precision, recall and paired examples of false positives, false negatives and merged buildings. The default prediction gallery uses a seeded sample of up to 12 foreground tiles and 4 empty controls, while metrics cover every tile in the split. Record Dice as a secondary overlap metric if reported. |
| Did a systems change help? | Compare runs on the same hardware and inputs, with repeated timings and a quality check. Report startup separately when it changes the interpretation. |
| Do distributed workers coordinate correctly? | Check sample partitioning, synchronised updates, a single checkpoint writer and a restart from a saved checkpoint. Compare one GPU with two nodes at the same effective batch size and training budget. Report both quality and elapsed time, even if the distributed run is slower. |
| Can someone else run the released model? | In a clean environment, use the published bundle by local path and verify CPU inference writes a correctly aligned mask and footprint polygons without cloud credentials. |
| Can the PV result be trusted for screening? | Test the area and unit conversions on known examples. Run identical scenarios against reference and predicted footprints, and examine disagreements at both building and pilot-area scales. |

When fixing a failure, use the smallest check that reproduces it. Keep dataset- or GPU-dependent evaluations separate from the quick local checks. Save figures for review alongside the run settings and tile IDs needed to reproduce them.

Prediction galleries save square JPEG pages (`prediction-gallery-preview-01.jpg`, then `prediction-gallery-preview-02.jpg`, etc.; up to four tiles and four panels per tile). The last page keeps the same dimensions even when partially filled. Rendering never affects scoring. See [Training and evaluation](TRAINING.md) for metric definitions and captioned baseline figures.
