# Fast multiscale classification

`automage classify-fast` uses the reviewed R3 multiscale workflow. It runs
physical-cover prompts at selected resolutions, adds at most two detailed
views, and retains complete raster, object and vector outputs. Input staging,
GPU inference, CPU assembly and verified server publication overlap across tiles.

## Run

```bash
automage classify-fast \
  --input /mounted/imagery/034_62-rgbi-7cm.tif \
  --out /mounted/results/new_run \
  --local-work /tmp/automage-new_run
```

For several tiles, replace `--input` with `--manifest tiles.json`:

```json
[
  {"id": "tile_a", "source": "/mounted/imagery/034_62-rgbi-7cm.tif"},
  {"id": "tile_b", "source": "/mounted/imagery/034_63-rgbi-7cm.tif"}
]
```

Sources are registered 4000 × 4000, north-up projected GeoTIFFs at approximately
7–14 cm GSD. Filenames begin with row and column; adjacent tiles in the same
directory supply context. Relative sources resolve against the manifest.
Both output directories must be empty and must be separate. Network locations
must be mounted filesystem paths. Use a native network mount for input reads
where available. Outputs retain the source grid and CRS.

The workflow uses RGB bands 1–3. Four-band sources are accepted, but NIR is not
used. It requires the existing SAM3 weights; no model training is involved.

```python
from automage import classify_fast
summary = classify_fast(
    manifest="tiles.json", out="/mounted/results/new_run",
    local_work="/tmp/automage-new_run",
)
```

## Resolution, confidence and decision rules

The default dictionary contains 46 unique physical-cover phrases and a separate
42-phrase context dictionary. The default allocation is:

| View | Physical-cover phrases | Purpose |
|---|---:|---|
| 1 m neighborhood view | 16 | Broad surfaces and large objects |
| Complete source tile, about 27 or 54 cm | 37 | Whole-object context and medium features |
| Up to two native/15 cm views | 32 per view | Resolve disagreement and finer features |

The 1 m context and cover calls reuse the image encoding. Nearly uniform,
decisive turf, ground-cover or water scenes can omit detailed views. Otherwise,
uncertainty and disagreement between broad views select their locations.

Instance detection defaults to 0.50, with 0.25 for turf, ground cover and water,
and 0.70 for concrete and other impervious surfaces. Instance masks use 0.50.
Semantic probabilities are retained at zero cutoff, independently of detections.
The stored weights are FP32, with FP16 inference autocast and prompt batches
of eight.

Cover decisions retain one competing evidence vector from a selected view.
Generic vegetation provides family evidence instead of automatically becoming
lawn. Strong broad surface evidence can reject contradictory weak hardscape.
Supported pools and vehicles receive limited precedence. The default context
competition rule resolves other-impervious/artificial-turf competition only
when both football-field context and artificial-turf evidence support it.
Context does not assign irrigation status.

Remaining valid pixels receive their strongest model-supported cover class.
Provenance 5 identifies this weaker completion; complete coverage does not
mean every label is correct. Provenance 6 records broad-surface protection,
and 7 records context-supported class competition. Values 1–4 retain instance,
dense separation, scale agreement and object consensus meanings.

## Change the dictionary or policy

```bash
automage classify-fast --manifest tiles.json \
  --fine-dictionary cover.json --context-dictionary places.json \
  --policy policy.json \
  --out /mounted/results/custom_run --local-work /tmp/automage-custom_run
```

The normal `classes → types → prompts` format remains authoritative for prompt
identities and class assignments. Class count and order can change. Rules refer
to class names rather than fixed IDs. Fine classes marked `role: "context"`
do not provide physical-cover labels.

`automage/fast/presets/policy.json` contains the default settings. Its
`multiscale` section controls:

- `terms`: ordered prompt lists for broad, medium and detail views. Supplied
  dictionary terms absent from all three lists run at every scale. Missing
  dictionary terms are ignored; a view with no selected terms uses the supplied
  dictionary. This makes replacement dictionaries usable without a hidden pool.
- `detection_threshold`, `class_thresholds`, `context_detection_threshold`:
  default cover, class-name and contextual detection cutoffs.
- `detail_budget`, `homogeneous_early_stop`, `challenge_coarse_conflicts`:
  allocation of detailed views.
- `family_prompts`, `stack_order`, `stack_confidence`, `context_competition`:
  named cover-family, supported precedence and contextual competition rules.
- `dense_completion`, `protect_broad`, `connected_water_identity`:
  completion, broad-surface protection and connected water-body IDs.
- `rendering_reference`, `rendering_source_families`,
  `minimum_rendering_span_ratio`: the tested correction for tiles with an
  exceptionally narrow RGB range. Unknown imagery families keep normal rendering.

The `class_roles` and `context_compatibility` sections also use class names.
When adopting a different class scheme, edit these lists to express its meanings.
Rules referring to absent classes contribute no class-specific override.
Every run saves its exact dictionaries, policy, source records and code hashes.

## Products and identities

Each `products/window/ID/` directory contains:

| Product | Content |
|---|---|
| `classes.tif` and `.aux.xml` | Native-grid cover IDs, class names, colors and counts |
| `objects.tif` | Reconciled object/region IDs |
| `classification.gpkg` | Objects, observed features, context and relationships |
| `decision_score.tif` | Decision evidence, including configured priority; not calibrated accuracy |
| `provenance.tif`, `unresolved.tif` | Assignment rule and any unresolved valid pixels |
| JSON records and previews | Identity events, relationships, rules and RGB/class overlays |

Keep the `.aux.xml` beside `classes.tif` for its QGIS legend. Non-overlapping
masks are polygonized together without changing their geometry. Entirely
outside fine detections are skipped before vectorization; intersecting masks
remain whole. Connected water cover gets coherent scene-local IDs. All other
classes retain the existing reconciliation. Separate source tiles still have
separate ID namespaces.

`raw/ID/VIEW/` retains every semantic probability band, exact prompt identities,
accepted detections, packed masks and rendered view. The lossless archive
restores the original float16 values:

```python
from automage.fast.probability_codec import read
probabilities = read("/mounted/results/run/raw/ID/VIEW/scores.npz")
```

Export a conventional multiband probability GeoTIFF with:

```bash
python -m automage.fast.export_probabilities \
  /mounted/results/run/raw/ID/VIEW /local/probabilities.tif
```

## Staging, stopping and timing

Source imagery and products are staged locally. Publication is checked with
SHA-256 before the tile's completion marker appears and its local files are
removed. `--keep-local` retains working data; failures retain unfinished work.
The source cache targets 8 GiB and is removed after a completed batch. Actively
used files can temporarily exceed the target. No extra environment is created.

Create `STOP_AFTER_TILE` in `--local-work` to stop after the current tile.
`--sequential` finishes delivery before starting another tile. Optional
`--prepared-inputs /mounted/previous/data` reuses verified context imagery,
never predictions; its earlier preparation belongs in first-use timing.

`runs/ID/pipeline_timing.json`, `timings.json`, and
`application_complete.json` separate input preparation, inference, outputs,
publication, individual delivery latency and batch throughput. Their overlapping
stages should not be added together. `runtime.json` records package source,
precision, GPU and source settings. Published paths remain resolvable after
local cleanup.

## Measured R3 result

The reviewed experiment completed 16 tiles in **13.15 minutes**, or **49.3 seconds
per tile** for the complete batch. Prediction through local outputs took
**21.3–45.0 seconds**; all 16 were below one minute. Individual input-to-verified-
server delivery had a median of **99.5 seconds**. OS/server caches were not
controlled. These are measurements on the AMD Radeon 8060S workstation.

On six reserved tiles, R3 got **69/90 fixed reference points correct**, versus
49/90 for the older packaged baseline. It corrected 21 errors and introduced
one. Assigned valid area was 100%; 18.0% used weaker completion evidence. Water,
large roofs and synthetic-field coherence improved. Canopy spreading, narrow
concrete and some rough-grass/turf confusion remain. These targeted references
are diagnostic results, not district-wide accuracy estimates.

Implementation provenance and package verification are recorded in
`fast-classification-origin.json` and `fast-classification-validation.json`.
