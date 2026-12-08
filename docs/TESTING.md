# Testing and evidence

The package smoke check currently verifies that Canopy installs and imports on a CPU without data. The remaining checks describe the evidence to add as each stage is implemented. See [the root README](../README.md#development-setup) for commands.

The pre-commit hook and GitHub Checks workflow run Ruff formatting, Ruff linting and pytest. Each check is visible by name in CI. These checks should stay runnable without a dataset or GPU; hardware-dependent measurements belong in the experiment workflows below.

| Question | Useful evidence |
| --- | --- |
| Do the masks line up? | Use small known geometries to check the pixel grid and nodata rules, then inspect imagery, polygons, and masks together on representative tiles. A synthetic fixture and an overlay answer different questions. |
| Are the splits independent? | Check for overlapping tiles and related crops across splits. Inspect a map of the actual manifests to catch geographic leakage a random tile split would hide. |
| Does the model generalise? | Choose checkpoints and thresholds on validation. Use the frozen test split for final comparisons. Rank by foreground IoU; show precision, recall and paired examples of false positives, false negatives and merged buildings. Record Dice as a secondary overlap metric if reported. |
| Did a systems change help? | Compare runs on the same hardware and inputs, with repeated timings and a quality check. Report startup separately when it changes the interpretation. |
| Do distributed workers coordinate correctly? | Check sample partitioning, synchronised updates, a single checkpoint writer and a restart from a saved checkpoint. Compare one GPU with two nodes at the same effective batch size and training budget. Report both quality and elapsed time, even if the distributed run is slower. |
| Can someone else run the released model? | In a clean environment, use the published bundle by local path and verify CPU inference writes a correctly aligned mask and footprint polygons without cloud credentials. |
| Can the PV result be trusted for screening? | Test the area and unit conversions on known examples. Run identical scenarios against reference and predicted footprints, and examine disagreements at both building and pilot-area scales. |

When fixing a failure, use the smallest check that reproduces it. Keep dataset- or GPU-dependent evaluations separate from the quick local checks. Save figures for review alongside the run settings and tile IDs needed to reproduce them.
