# Canopy project manual

Canopy starts with building footprint segmentation from satellite imagery and uses those footprints to estimate indicative solar PV potential. The manual covers what each part means, how the parts connect, and what makes a result trustworthy.

## Layer 1: Project-wide guides

| Page | Read it to understand |
| --- | --- |
| [Architecture](ARCHITECTURE.md) | How the planned local and AWS workflow connects preparation, training, evaluation, model releases and inference. Includes the Mermaid diagram and milestone links. |
| [Cloud training](CLOUD_TRAINING.md) | Modal preparation, launch, persistence, and recorded baseline results. |
| [Workflows](WORKFLOWS.md) | Dagster assets and jobs, composed compute backends, and manual held-out test evaluation. |
| [Training and evaluation](TRAINING.md) | Train/validation/test responsibilities, metric definitions, example curves, and prediction previews. |
| [Testing](TESTING.md) | What constitutes evidence for geographic alignment, model quality, and PV screening. |
| [Development](DEVELOPMENT.md) | Where changes belong and how to keep code, notebooks, results, and the manual in sync. |

## Layer 2: Core domains

| Page | Read it to understand |
| --- | --- |
| [Domain language](core/CONTEXT.md) | The terms used across the code, notes, and results. |
| [Building footprints](core/FOOTPRINTS.md) | How imagery and annotations become masks, masks become polygons, and errors carry downstream. |
| [Solar PV screening](core/SOLAR_PV.md) | How footprint area becomes an estimate of capacity and generation, and where assumptions matter. |

## Layer 3: Guides next to the work

- [Notebook README](../notebooks/README.md): guidance for future SpaceNet and solar-result inspection notebooks.
- [Notebook AGENTS.md](../notebooks/AGENTS.md): working rules specific to that directory.
- [Experiments README](../configs/experiments/README.md): how to create and validate experiment TOML files.
- [Root README](../README.md) and [root AGENTS.md](../AGENTS.md): runnable commands and repository-wide conventions.

Add a new page when a topic has decisions or rules worth recording. A new directory is useful when several pages share a subject.
