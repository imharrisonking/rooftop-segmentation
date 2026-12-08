# Building footprints

The original Limehouse notebooks investigated whether mapped outlines could be adjusted using edges visible in imagery. The planned Canopy benchmark uses the [official SpaceNet 2 footprint annotations](https://spacenet.ai/spacenet-buildings-dataset-v2/) as reference polygons. A footprint is the unit of area we carry into solar screening; the mask is its representation on the image grid.

## What makes a usable example

- The imagery and reference polygons must describe the same tile. Rasterize onto the imagery's grid with its coordinate reference and transform. Use overlays to inspect alignment.
- Keep annotated empty tiles, missing annotations, and nodata distinct. Only an annotated empty tile is evidence of background throughout the observed tile.
- Group geographically related inputs before splitting them. Overlapping tiles and crops of the same scene belong together.

## What a mask can tell us

The binary baseline predicts building foreground. It can produce a good area estimate without preserving individual building identity. For example, two terraced houses may become one connected prediction: the total area may still be close, while neither house can be assessed separately. Keep the original reference polygons for comparisons that count individual buildings.

Review both pixel overlap and example predictions before drawing downstream conclusions. See [Testing](../TESTING.md) for the evidence expected and [Solar PV screening](SOLAR_PV.md) for how footprint errors affect the estimates.
