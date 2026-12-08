# Canopy architecture

Canopy is an installable Python project with interactive notebooks alongside it. The current repository contains the package scaffold and a historical Limehouse rooftop experiment. The SpaceNet 2 and solar PV stages below describe the planned workflow.

## How the stages fit

```text
Imagery + reference polygons → aligned masks + spatial split
                                      ↓
                           trained segmentation model
                                      ↓
New imagery → georeferenced mask → predicted footprint polygons
                                              ↓
Reference or predicted footprints + PV assumptions → screening estimates
```

| Stage | What it hands to the next stage |
| --- | --- |
| Data preparation | Paired tiles and masks with a manifest identifying location, labels, and split. |
| Training and evaluation | A checkpoint and a run record explaining which split, settings, and metrics produced it. |
| Inference | A mask on the imagery's grid plus footprint polygons with known coordinates. |
| Solar PV screening | Per-footprint and area-wide estimates with the assumptions used to calculate them. |

## Why these boundaries matter

- **Geography stays attached to outputs.** A visually plausible mask is useful only if it aligns with the source image; a polygon needs known coordinates before it can support an area calculation.
- **Screening accepts reference or predicted footprints.** Running the same calculation on both exposes the effect of segmentation error separately from PV assumptions.
- **Notebooks are a view into the workflow.** Reusable code belongs in [`src/canopy/`](../src/canopy/). The [notebooks](../notebooks/README.md) inspect the same manifests, predictions, and plots as normal project runs.

See [Building footprints](core/FOOTPRINTS.md) and [Solar PV screening](core/SOLAR_PV.md) for the domain rules behind these handoffs.
