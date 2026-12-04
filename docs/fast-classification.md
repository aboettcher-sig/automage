# Faster coarse-to-fine classification

`automage classify-fast` packages the accelerated workflow used in the December
3–4 application. It combines broad views with selected native-resolution views,
keeps one SAM3 model loaded across tiles, and overlaps input, inference, object
assembly and publication. The original `automage classify` command remains
available for its full window grid and optional superpixels.

## Run

Use a local GPU environment with AutoMage installed. Sources are registered
4000 × 4000, north-up projected GeoTIFFs, approximately 7–14 cm GSD. Names must
begin with row and column, such as `031_48-rgbi-7cm.tif`; adjacent tiles belong
in the same directory on the same grid. Bands 1–3 are RGB. Four-band sources
are accepted; this SAM3 workflow uses their RGB bands. Source CRS units are
converted to metres for scheduling, and outputs retain the original grid.

```bash
automage classify-fast \
  --input /mounted/imagery/031_48-rgbi-7cm.tif \
  --out /mounted/results/new_run \
  --local-work /tmp/automage-new_run
```

Both output directories must be empty. Server locations must be mounted
filesystem paths. To process several tiles, replace `--input` with
`--manifest tiles.json`. The manifest contains:

```json
[
  {"id": "tile_031_48", "source": "/mounted/imagery/031_48-rgbi-7cm.tif"},
  {"id": "tile_031_49", "source": "/mounted/imagery/031_49-rgbi-7cm.tif"}
]
```

Relative source paths resolve against the manifest's directory. IDs must be
unique directory names. The Python interface runs the same worker:

```python
from automage import classify_fast

summary = classify_fast(
    manifest="tiles.json",
    out="/mounted/results/new_run",
    local_work="/tmp/automage-new_run",
    fine_dictionary="cover.json",
    context_dictionary="places.json",
)
```

## Dictionaries and policy

The included 38-prompt cover and 42-prompt context dictionaries reproduce the
tested configuration. They are defaults, not required inputs:

```bash
automage classify-fast --manifest tiles.json \
  --fine-dictionary cover.json --context-dictionary places.json \
  --policy policy.json \
  --out /mounted/results/custom_run --local-work /tmp/automage-custom_run
```

Both dictionaries use the normal AutoMage `classes → types → prompts` format.
Class IDs are one-based positions in the supplied dictionary; the number and
order can change. Fine cover uses up to 255 class slots, with zero reserved
for unresolved pixels. Fine entries explicitly marked `role: "context"` do
not supply physical cover labels. Context is evaluated separately.

The default policy is `automage/fast/presets/policy.json`. Its optional
`class_roles` lists refer to **class names**, not numeric positions. They
identify small-feature priorities, broad objects to revisit, classes whose
disconnected masks represent separate objects, complex places, and context
regions to divide at roads. `context_compatibility` names the cover classes
allowed in particular context relationships. Adapt these lists when changing
the classification scheme. Names absent from a dictionary contribute no rule;
the general uncertainty and boundary scheduler still operates. Unlisted
context prompts use spatial containment with any active cover class.

The packaged runner uses `fusion: "coherent_view"` and `guided_views: 0`.
Native-view budget, decision cutoffs and the named class rules remain policy
settings; alternative experimental fusion/guidance methods are not included.

Every run saves the exact dictionaries, policy, source identities, rendering,
view selections, runtime settings and code hashes.

## Classification sequence

1. Read the tile and neighboring imagery through a local source cache. Render
   all views with the central tile's RGB stretch.
2. Evaluate the context dictionary at 1 m and the cover dictionary at 30 cm.
   On the tested source grids this means one context view and one or four
   initial cover views.
3. Select up to eight native views from unresolved cover, competing labels,
   boundaries and small-feature priorities. The policy includes two boundary
   looks and two checks inside apparently settled areas. All cover prompts
   compete within each selected view.
4. Combine the evidence on the native grid. Preserve each view's competing
   class vector when choosing between views. Accepted broad objects can change
   class when separated native observations corroborate a replacement.
5. Reconcile overlapping detections, build object IDs, and export the raster,
   vector, context and relationship products. Verify copied files with SHA-256
   before marking the tile complete and deleting its local working data.

The default inference uses prompt batches of eight, FP32 model weights and
FP16 autocast. Instance detection and mask cutoffs are 0.5. Full semantic-head
probabilities are retained at threshold zero in float16, without gating them
by instance detection. The subsequent cover decision has its own evidence
and margin rules in the policy. Context influences scheduling and grouping;
it does not assign cover or irrigation status.

Objects here are reconciled detections and supported semantic regions, rather
than the optional SLIC superpixels from the ordinary command. IDs are coherent
across views within a source tile; separate source tiles still have separate
ID namespaces. Unresolved areas remain marked in the output.

## Where the speed comes from

- Reuse image tensors, text embeddings, static coordinates, and image-only
  attention across prompt batches. Keep the model and autocast session alive.
- Pack accepted masks on the GPU and avoid unused postprocessing conversions.
- Keep evidence in memory and reduce per-view class scores to compact exact
  summaries, preserving float16 rounding and tie order.
- Crop geometry work to occupied bounds, reuse identical clipping operations,
  and parallelize the existing object assignment across cover classes.
- Compress complete probability arrays with a lossless residual codec. The
  reader restores the original float16 bits and verifies their checksum.
- Overlap bounded input, CPU, archive and publication work across tiles. A
  transfer gate prevents competing server reads and writes on the same link.

The source cache targets 8 GiB; actively used files can temporarily exceed the
target. Worker counts and cache size are command options. Completed tile data
are removed locally after verification; the source cache is removed when the
batch finishes. Small timing manifests remain. `--keep-local` retains working
data, and a failure retains unfinished data. Create `STOP_AFTER_TILE` in the
local working directory to stop after the current tile.

`--sequential` finishes delivery before starting the next tile. Optional
`--prepared-inputs /mounted/prior_context/data` reuses existing exact context
imagery after checking source identities, rendering and dimensions. It reuses
no predictions. Its preparation cost belongs in first-use timing. The command
does not change the machine's power profile.

## Outputs

Each tile is in `products/window/ID/`:

| Product | Content |
|---|---|
| `classes.tif` | Cover class IDs on the native source grid |
| `classes.tif.aux.xml` | GDAL/QGIS class names, colors and pixel counts; keep beside the TIFF |
| `objects.tif` | Reconciled object IDs; unresolved pixels remain zero |
| `decision_score.tif` | Retained evidence strength |
| `unresolved.tif`, `provenance.tif` | Unassigned cover and the rule supporting each assignment |
| `classification.gpkg` | Objects, observed features, context and relationship tables |
| JSON records and previews | Identity events, relationships, coverage and image overlays |

`raw/ID/VIEW/` preserves `scores.npz`, packed masks, exact prompt identities,
detection records, view geometry and the rendered image. Read probabilities:

```python
from automage.fast.probability_codec import read
probabilities = read("/mounted/results/run/raw/ID/VIEW/scores.npz")
```

Or export a conventional multiband GeoTIFF, with one named band per prompt:

```bash
python -m automage.fast.export_probabilities \
  /mounted/results/run/raw/ID/VIEW /local/probabilities.tif
```

`complete.json` appears in a published tile only after its scientific products
have been verified. Per-tile timing and checksums are in `runs/ID/`.
`application_complete.json` summarizes the batch; `runtime.json` records the
environment and configuration. View metadata can retain original staging
paths; the package resolves these relative to the published run after cleanup.

## Measured performance

On the AMD Radeon 8060S workstation, the four-tile raw-imagery application took
249.49 seconds through verified scientific-product delivery: **62.37 seconds
per tile** as a batch average. The first delivery took 122.72 seconds; subsequent
deliveries averaged 42.24 seconds apart. Individual input-to-delivery latencies
were 75.21–122.45 seconds. These figures include context reads, inference,
object and vector exports, archival and server verification.

A separate 12-tile test with context imagery already prepared averaged 56.26
seconds per tile. That number excludes its prior context preparation. These
measurements establish approximately one-minute batch throughput on this
hardware and storage connection, not a guarantee of sub-minute isolated runs.

The four-tile run used two approximately 7 cm and two approximately 14 cm tiles,
with 10 and 13 model views respectively. Changing dictionaries, imagery,
policy, GPU or storage changes the workload. Coverage in those four examples
was 43.4–94.8%; the reservoir scene retained substantial unresolved water.
This integration preserves the existing classification method and its outputs.

Implementation provenance is recorded in
[`fast-classification-origin.json`](fast-classification-origin.json). Package
integration checks are recorded in `fast-classification-validation.json`.

Integration verification reran one of the four application tiles from raw
imagery through the package command. All five output rasters, the ten views'
semantic probability bits and accepted masks, vector attributes/geometries,
and identity/relationship records matched the earlier run. The isolated run
took 98.64 seconds, including 52.94 seconds preparing source/context imagery.
The package tests also exercise replacement dictionaries with different class
counts and IDs, metadata, probability decoding and publication/cleanup.
