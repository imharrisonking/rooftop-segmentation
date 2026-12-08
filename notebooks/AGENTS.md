# Notebook guide

- Follow the [repository guide](../AGENTS.md) and read the relevant page in the [project manual](../docs/CONTENTS.md) before changing an inspection workflow.
- Keep new notebooks thin: import reusable operations from `canopy` and read the same manifests and run outputs used by the package. Record which split or run an example displays.
- Prefer validation examples while developing a model. Keep [the test split held out](../docs/TESTING.md) until the comparison is frozen.
- Preserve the notebook sources, saved outputs, and environment files in `legacy/` as historical records. Put adapted helpers in the package and new inspections outside `legacy/`.
