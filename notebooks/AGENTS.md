# Notebook guide

- Follow the [repository guide](../AGENTS.md) and read the relevant page in the [project manual](../docs/CONTENTS.md) before changing an inspection workflow.
- Keep new notebooks thin: import reusable operations from `canopy` and read the same manifests and run outputs used by the package. Record which split or run an example displays.
- Prefer validation examples while developing a model. Keep [the test split held out](../docs/TESTING.md) until the comparison is frozen.
- Keep notebooks focused on interactive inspection and explanation. Promote reusable logic into `src/canopy/`; do not duplicate data preparation, training, or evaluation implementations in notebooks.
- Keep downloaded data, checkpoints, and generated run outputs in their ignored data/run locations. Avoid committing large or reproducible outputs; link to the source run and record split, checkpoint, and config when a figure is discussed.
