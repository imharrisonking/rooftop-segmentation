# Testing and evidence

The package smoke check currently verifies that Canopy installs and imports on a CPU without data. The remaining checks describe the evidence to add as each stage is implemented. See [the root README](../README.md#development-setup) for commands.

| Question | Useful evidence |
| --- | --- |
| Do the masks line up? | Use small known geometries to check the pixel grid and nodata rules, then inspect imagery, polygons, and masks together on representative tiles. A synthetic fixture and an overlay answer different questions. |
| Are the splits independent? | Check for overlapping tiles and related crops across splits. Inspect a map of the actual manifests to catch geographic leakage a random tile split would hide. |
| Does the model generalise? | Choose checkpoints and tune on validation. Use the frozen test split for final comparisons. Show foreground IoU and Dice alongside representative false positives, false negatives, and merged buildings. |
| Did a systems change help? | Compare runs on the same hardware and inputs, with repeated timings and a quality check. Report startup separately when it changes the interpretation. |
| Can the PV result be trusted for screening? | Test the area and unit conversions on known examples. Run identical scenarios against reference and predicted footprints, and examine disagreements at both building and pilot-area scales. |

When fixing a failure, use the smallest check that reproduces it. Keep dataset- or GPU-dependent evaluations separate from the quick local checks. Save figures for review alongside the run settings and tile IDs needed to reproduce them.
