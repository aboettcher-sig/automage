# Standalone SLIC objects

`automage objects` generates the same deliverable structure as
`automage classify --objects`, without loading SAM3 or running inference.
Both commands call `automage.objects.export` for the SLIC/QC products.

From an existing standard classification:

```bash
automage objects --input image.tif --classification standard_tile --out slic_tile
```

From a completed `classify-fast` tile:

```bash
automage objects --input image.tif \
  --classification fast_outputs/products/window/tile_id \
  --dictionary dictionary_fine.json --out slic_tile \
  --local-work /local/scratch/objects
```

The dictionary is required for fast inputs so class IDs have an explicit meaning.
Without `--classification`, objects are generated from imagery with
`unclassified` as their initial label. The command works on CPU and never loads
model weights. Saved classification inputs are read-only; `--out` must be new.

## Output contract

The output contains the same files as the standard objects workflow:

- `classification.gpkg`: `features`, `objects`, `object_features`, and the
  `polygon_qc_keys` table, with the standard field names and SQL types.
- `objects.tif`: uint32 SLIC IDs, source pixel grid and CRS; 0 outside valid area.
- `features/*.tif`: float64 score and feature-ID bands, as in the standard export.
- `overview.png` and `summary.json`.

Objects include `object_id`, `plot_id`, `class_proposed`, `class_auto`,
`class_final`, `purity`, `needs_review`, `reviewed`, `notes`, `pixel_count`,
`area_m2`, `feature_count`, and `top_feature_id`. Corrections are initially
pending. The QC plugin needs no changes. Standard default review units are 25 m.

For standard inputs, proposed labels and links use the same rule as a standard
`--objects` run. For fast inputs, proposed labels use the dominant saved
`classes.tif` value within each SLIC object; purity is that class's pixel fraction.
The saved `observed_features` geometries become the standard `features` layer,
preserving their original `object_id` as `feature_id`. All positive-area
object/feature links are retained. Fast exports do not contain per-feature
prompt/concept strings; these standard fields contain empty JSON lists.
Fast reconciled object IDs are not used as SLIC IDs.

## Object controls and parcel review

The existing defaults remain: 28 px target width, compactness 12, 2048 px blocks,
and 0.8 class purity for review flags. Both entry points now use normal SLIC grid
seeds on fully valid blocks, avoiding unnecessary masked centroid clustering.
Partial blocks retain masked SLIC. This can change boundaries compared with
older releases that passed a mask even for fully valid blocks. The standard
and standalone entry points produce the same objects from the same inputs
and settings in this release.

- `--object-region-px N` sets target width in source pixels.
- `--object-region-m M` instead sets approximate ground width, converted using
  the source's ground sampling distance. It is not an area or maximum-size bound.
- `--object-compactness C` controls spatial regularity versus image boundaries.
- `--object-block 0` segments the whole image without internal block seams;
  positive values bound the per-block memory requirement.
- `--object-purity P` sets the mixed-class review flag threshold.

To segment one parcel and use its ID as the QC review unit:

```bash
automage objects --input parcel_imagery.tif --classification fast_tile \
  --dictionary dictionary_fine.json --out parcel_objects \
  --boundary parcel.gpkg --boundary-layer parcels --plot-id 29142 \
  --object-block 0
```

The boundary file defines the requested footprint. Pass only the selected
parcel, or a file whose polygons collectively define that one review footprint.
An imagery crop must align with, and fit within, the saved classification grid.
The source image must cover the requested parcel; no neighbouring tiles are
automatically fetched or mosaicked. Zero-valued saved cover pixels are retained
as unclassified pixels, not excluded from segmentation.

## Timing and staging

`summary.json` records image reads, SLIC, label assignment, polygonization,
object/feature links, vector writing, feature raster export and overview timing.
The overall `seconds` includes all generation work. With `--local-work`, it also
includes input transfer and verified publication. Staging uses the existing
AutoMage verified-copy routine and removes temporary files after success.
Failed staging is retained at the printed path. No GPU worker is started.

Object controls expose existing SLIC choices; they are not a claim that SLIC
regions correspond one-to-one with real-world objects. Compare boundaries in
the imagery when choosing target width and compactness.

## Parcels spanning saved fast tiles

Use `--classification-manifest` instead of `--classification` when a review
footprint crosses tile boundaries. The JSON is a list of saved tile products:

```json
[
  {"id": "tile_a", "product": "/local/cache/tile_a"},
  {"id": "tile_b", "product": "/local/cache/tile_b"}
]
```

```bash
automage objects --input parcel_imagery.tif \
  --classification-manifest inputs.json --dictionary dictionary.json \
  --boundary parcel.gpkg --boundary-layer parcels --plot-id 29142 \
  --out parcel_outputs
```

Stage these inputs locally before calling the command; `--local-work` currently
accepts single-classification inputs only. Each source must have its original
`complete.json`, `classes.tif`, and `classification.gpkg` with `observed_features`.
The class raster is mosaicked on the imagery grid by nearest neighbour; the first
valid source in manifest order wins overlaps. Class 0 remains valid unclassified
cover. Any requested valid imagery pixel missing from every saved tile raises an
error, rather than publishing partial parcel coverage.

Saved feature geometries are intersected directly with the requested footprint.
They are not dissolved, reconstructed from ID rasters, or repaired. Feature IDs
use `(source_position << 32) + original_id` to avoid collisions between tiles;
`source_features.csv` records the original IDs. Standard SLIC generation and
exports then run unchanged. This mode also saves the prepared `classes.tif` and
input provenance in `summary.json`. Use positive `--object-block` values to bound
memory for large parcels. No model inference is performed.

Single-segment masked blocks retain each connected valid component as an object.
This handles tiny parcel-edge slivers where the underlying masked-SLIC centroid
spacing is zero and would otherwise leave valid pixels without object IDs.
In blocks requesting multiple segments, masked SLIC can also omit tiny
disconnected components, sometimes leaving only part of one assigned. If the
whole affected component fits one configured target segment, it is retained as
one object. All other SLIC regions stay unchanged. Larger incomplete components
still fail the coverage check rather than receiving an arbitrary replacement.
