# Building footprints

The original Limehouse notebooks investigated whether mapped outlines could be adjusted using edges visible in imagery. The planned Canopy benchmark uses the [official SpaceNet 2 footprint annotations](https://spacenet.ai/spacenet-buildings-dataset-v2/) as reference polygons. A footprint is the unit of area we carry into solar screening; the mask is its representation on the image grid.

The initial `canopy prepare-spacenet2` command pairs 3-band RGB GeoTIFFs and per-tile GeoJSON labels by the canonical AOI plus `img` index. It reprojects labels onto the image CRS and rasterizes at the image dimensions and affine transform, using pixel-center inclusion. In the mask, `1` means building, `0` means observed background, and `255` means nodata. When a GeoJSON file has no legacy `crs` member, its coordinates are treated as WGS 84 longitude/latitude (RFC 7946). Spatial blocks use the imagery's projected metre CRS or derive a local UTM CRS for geographic imagery. The output snapshot keeps source imagery, original labels, masks, relative paths, and content hashes together.

The initial real-data smoke test fetched individual Paris image/label objects, not the 5.3 GB AOI archive. It confirmed the SpaceNet source imagery uses EPSG:4326; the spatial split therefore uses local UTM metres while rasterization remains on the original image grid. Preparation requires a shared image CRS, derives the split CRS from the first paired image, and records both in every successful snapshot. Four tiles exercise three spatial blocks. This checks pairing and mask alignment mechanics, not model readiness or full-AOI split quality.

## What makes a usable example

- The imagery and reference polygons must describe the same tile. Rasterize onto the imagery's grid with its coordinate reference and transform. Use overlays to inspect alignment.
- Keep annotated empty tiles, missing annotations, and nodata distinct. Only an annotated empty tile is evidence of background throughout the observed tile.
- Canopy assigns complete projected-coordinate grid blocks to train, validation, or test, stratified by per-block building density so each split mixes dense urban, suburban, and sparse neighborhoods. The baseline and pilot configs use 1 km blocks with a 0 m guard band (assigning each tile by its centroid so grid-line-crossing tiles are kept); the small smoke config retains 5 km blocks with a 200 m guard band. Review both coordinate and RGB-backed split maps for the AOI.
- Keep downloaded SpaceNet archives separate from the portable prepared snapshot. The snapshot contains the chosen RGB images, original GeoJSON, raster masks, checksums and manifest, so it can move between local and AWS storage as one unit.

## What a mask can tell us

The binary baseline predicts building foreground. It can produce a good area estimate without preserving individual building identity. For example, two terraced houses may become one connected prediction: the total area may still be close, while neither house can be assessed separately. Keep the original reference polygons for comparisons that count individual buildings.

Review both pixel overlap and example predictions before drawing downstream conclusions. See [Testing](../TESTING.md) for the evidence expected and [Solar PV screening](SOLAR_PV.md) for how footprint errors affect the estimates.
