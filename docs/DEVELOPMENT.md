# Development

Use the [root README](../README.md) to get running, the [project map](CONTENTS.md) to understand the part you are changing, and the [GitHub issues](https://github.com/imharrisonking/canopy/issues) for work that is planned or underway. The manual explains decisions that will still matter after the issue closes.

## Where a change belongs

- Put reusable operations such as manifest creation, mask generation, evaluation, and plotting in [`src/canopy/`](../src/canopy/). Add a new module when there is an operation to put in it.
- Use [`notebooks/`](../notebooks/README.md) to explore and explain results. Promote useful notebook logic into the package when it needs to be reproduced or tested.
- Keep published outputs traceable: a result should identify its data split, settings, and the run or checkpoint that produced it. Keep large generated files and downloaded datasets outside Git.
- Follow the branch, commit, and release conventions in [AGENTS.md](../AGENTS.md). Release PRs record version changes; an issue records the reasoning behind the work.

## Keep the map useful

Update the relevant manual page alongside the code when you change what a term means, what a stage promises, or how to judge the output. For example, adding a new mask class changes the footprint page; altering how tiles are held out changes the testing page. A helper rename that changes none of those things usually needs no manual edit.

Keep shared rules in the root guide and record directory-specific rules in a nested `AGENTS.md` only when they add something useful. Use a nearby README for human orientation. Link to existing explanations when they apply.
