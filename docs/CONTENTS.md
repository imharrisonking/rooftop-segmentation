# Canopy project manual

Canopy starts with building footprint segmentation from satellite imagery and uses those footprints to estimate indicative solar PV potential. The manual covers what each part means, how the parts connect, and what makes a result trustworthy.

## Layer 1: Project-wide guides

| Page | Read it to understand |
| --- | --- |
| [Architecture](ARCHITECTURE.md) | How the planned local and AWS workflow connects preparation, training, evaluation, model releases and inference. Includes the Mermaid diagram and milestone links. |
| [Cloud training plan](CLOUD_TRAINING.md) | The proposed one-GPU EC2 run, its prerequisites, validation steps, and the decisions to confirm before launch. |
| [Testing](TESTING.md) | What constitutes evidence for geographic alignment, model quality, and PV screening. |
| [Development](DEVELOPMENT.md) | Where changes belong and how to keep code, notebooks, results, and the manual in sync. |

## Layer 2: Core domains

| Page | Read it to understand |
| --- | --- |
| [Domain language](core/CONTEXT.md) | The terms used across the code, notes, and results. |
| [Building footprints](core/FOOTPRINTS.md) | How imagery and annotations become masks, masks become polygons, and errors carry downstream. |
| [Solar PV screening](core/SOLAR_PV.md) | How footprint area becomes an estimate of capacity and generation, and where assumptions matter. |

## Layer 3: Guides next to the work

- [Notebook README](../notebooks/README.md): human orientation for interactive work and the archived Limehouse experiment.
- [Notebook AGENTS.md](../notebooks/AGENTS.md): working rules specific to that directory.
- [Scripts README](../scripts/README.md): orientation for thin provider-specific launch adapters.
- [Training-engine structure research](research/training-engine-structure.md): first-party source comparison and a scoped refactor recommendation.
- [Root README](../README.md) and [root AGENTS.md](../AGENTS.md): runnable commands and repository-wide conventions.

Add a new page when a topic has decisions or rules worth recording. A new directory is useful when several pages share a subject.
