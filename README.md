# AutoMage

Automated image analysis for georeferenced imagery.

Give AutoMage a GeoTIFF and a classification dictionary to detect and map features with SAM3. Use the included dictionary or supply your own. Optionally generate non-overlapping superpixels with proposed class labels for review.

The SAM3 model is included with the package.

## Install

Requires Python 3.12+, a GPU with compatible PyTorch, and [Git LFS](https://git-lfs.com/) to retrieve the bundled model.

```bash
git lfs install
git clone https://github.com/aboettcher-sig/automage.git
cd automage
python -m pip install .
```

## Python

```python
from automage import Config, classify

classify(
    "image.tif",
    "results",
    Config(objects=True),
)
```

Use `Config(dictionary="classes.json")` to supply a custom dictionary.

## Command line

```bash
automage classify --input image.tif --out results --objects
```

Omit `--objects` to generate features only. Add `--dictionary classes.json` to use a custom dictionary.

Generate the standard SLIC objects from saved classification without rerunning SAM3:

```bash
automage objects --input image.tif --classification saved_tile --out objects_tile
```

This also accepts `classify-fast` tile products with `--dictionary classes.json`.
The output uses the same standard GeoPackage/QC structure. See
[standalone objects](docs/objects.md) for parcel boundaries, controls and local staging.

### Faster coarse-to-fine classification

`classify-fast` uses the reviewed R3 workflow: resolution-specific prompts,
class-specific confidence and up to two adaptive native/15 cm views. It exports
complete cover/ID rasters, GeoPackages and all per-prompt semantic probabilities.
It stages imagery locally and verifies publication before removing local data.

```bash
automage classify-fast --input /mounted/imagery/031_48-rgbi-7cm.tif \
  --out /mounted/results/new_run --local-work /tmp/automage-new_run
```

Supply `--fine-dictionary cover.json` and `--context-dictionary places.json`
to replace the included defaults. Use `--manifest tiles.json` for a batch.
See [the process, configuration, outputs and measured timing](docs/fast-classification.md).

### Server inputs with local processing

Add `--local-work /path/on/local/disk` to stream a mounted server input locally,
process it, and return verified outputs to the server:

```bash
automage classify --input /mounted/share/inputs --out /mounted/share/results \
  --local-work /local/scratch/automage --dictionary classes.json --objects \
  --autocast-dtype float16 --prompt-batch 8
```

The local directory must be empty for a new run. Input names and the normal
`classification.gpkg`, feature rasters and `.work` directories are preserved.
One input downloads ahead of one GPU worker; one CPU process exports and uploads
the previous scene. Files stream in 4 MiB chunks. At most two output sets and
three input scenes occupy local storage; available space is checked against the
configured output allowance before starting.

Server scene directories become visible only after all files pass checksum
verification. Their `staging.json` records original input paths, settings and
transfer checksums. Local scene files are removed only after publication succeeds.
An interrupted upload leaves the complete local result available. Rerun the same
command with `--resume` to retry the upload and skip verified completed scenes.
Interrupted inference/export is retained for inspection; it is not a per-window
checkpoint. Keep the local directory on persistent storage if it must survive a
reboot. The mounted share must support directory renames.

Staging does not change precision by itself. The FP16 option above is explicit;
omit it when exact float32 reproduction is needed.

## Outputs

- **GeoPackage** — detected features, optional superpixel objects, and their relationships.
- **GeoTIFFs** — feature IDs and scores by class, plus optional superpixel IDs.
- **Preview** — an overview of the results.
- **Summary** — processing settings and result counts.

Features can overlap. Superpixels divide the image into non-overlapping objects, with proposed labels and fields for review in GIS software.

With `--objects`, load the `objects` layer from `classification.gpkg` into Polygon QC.
Objects are grouped into 25 m review plots using the metric CRS recorded in the summary.
`class_auto` preserves the original `class_proposed` label, and the GeoPackage carries
the dictionary's class key for the plugin. Review edits use `class_final` and `reviewed`.

## Demo

Try the [demo notebook](notebooks/AutoMage_Demo.ipynb) locally or in Google Colab with a GPU runtime. It includes a sample GeoTIFF.

## Continuous semantic probability output

Use `--output-mode semantic --target-gsd 1 --threshold 0` with `classify`
(including `--local-work` staging) to retain SAM3's semantic-head probabilities.
`semantic_probabilities.tif` has one float32 band per exact prompt, on the
inference grid, with NaN outside valid imagery. Probabilities are never gated by
instance scores or binarized. Overlapping windows use the maximum per prompt.
`prompts.json` records each band and its dictionary identities;
`semantic_labels.tif` identifies the highest-probability band, and
`semantic_probability.tif` records that probability. These are independent
prompt scores, not probabilities normalized across the dictionary.

This output mode produces semantic rasters rather than instance feature vectors
or superpixels. The default `features` mode and its existing exports are unchanged.

Add `--semantic-dtype uint8` to store both probability rasters as
`round(probability * 254)`, with values 0–254 representing 0–1 and 255 reserved
for nodata. Each probability band records GeoTIFF scale `1/254`, offset `0`, and
quantization tags; the summary records the encoding too. Readers that return
raw bytes must mask 255 and multiply by `1/254`. The maximum quantization error
is `1/508` (about 0.00197). This reduces uncompressed probability storage to a
quarter of float32; compressed size and write time depend on the imagery.

Overlapping windows still use the per-prompt maximum, ignoring nodata.
`semantic_labels.tif` remains uint16: 1-based prompt band IDs, 65535 for nodata,
and 0 where every prompt rounded to zero. Rounding can create ties; the lowest
band ID wins. Without `--semantic-dtype uint8`, float32 output remains the default.

Add `--no-semantic-work-copy` to keep the three semantic rasters only in the
scene output directory. The `.work` directory retains provenance and checksum
references to those files, so verification, staging publication, and resume
still check the rasters. Keep the scene and `.work` directories together.

```bash
automage classify --input image.tif --out results --output-mode semantic \
  --semantic-dtype uint8 --no-semantic-work-copy
```
