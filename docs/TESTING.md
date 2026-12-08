# Testing and evidence

The fast suite verifies package import and deterministic geospatial behaviour using synthetic fixtures. An optional `integration`-marked test exercises the real Paris SpaceNet files when the small subset described in the [README](../README.md#prepare-a-spacenet-2-snapshot) exists locally. Without those files, pytest reports that one test as skipped; CI does not download the dataset. The remaining checks describe evidence to add as each stage is implemented.

The pre-commit hook and GitHub Checks workflow run Ruff formatting, Ruff linting and pytest. Each check is visible by name in CI. These checks should stay runnable without a dataset or GPU; hardware-dependent measurements belong in the experiment workflows below.

| Question | Useful evidence |
| --- | --- |
| Do the masks line up? | Use synthetic GeoTIFF/GeoJSON pairs with known CRS, affine transform, polygon pixels, and nodata to check the rasterization contract. Then inspect real imagery, polygons, and masks together on representative tiles. A synthetic fixture and a SpaceNet overlay answer different questions. |
| Are the splits independent? | Check that each projected grid block occurs in exactly one split, and that tiles intersecting the configured guard band are excluded and recorded. Inspect the saved split map to review the resulting geography before training. |
| Does the model generalise? | Choose checkpoints and thresholds on validation. Use the frozen test split for final comparisons. Rank by foreground IoU; show precision, recall and paired examples of false positives, false negatives and merged buildings. Record Dice as a secondary overlap metric if reported. |
| Did a systems change help? | Compare runs on the same hardware and inputs, with repeated timings and a quality check. Report startup separately when it changes the interpretation. |
| Do distributed workers coordinate correctly? | Check sample partitioning, synchronised updates, a single checkpoint writer and a restart from a saved checkpoint. Compare one GPU with two nodes at the same effective batch size and training budget. Report both quality and elapsed time, even if the distributed run is slower. |
| Can someone else run the released model? | In a clean environment, use the published bundle by local path and verify CPU inference writes a correctly aligned mask and footprint polygons without cloud credentials. |
| Can the PV result be trusted for screening? | Test the area and unit conversions on known examples. Run identical scenarios against reference and predicted footprints, and examine disagreements at both building and pilot-area scales. |

When fixing a failure, use the smallest check that reproduces it. Keep dataset- or GPU-dependent evaluations separate from the quick local checks. Save figures for review alongside the run settings and tile IDs needed to reproduce them.
