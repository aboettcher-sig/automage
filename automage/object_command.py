"""Generate the standard SLIC/QC deliverables without running inference."""
from contextlib import ExitStack
import dataclasses
import json
import math
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np
import pyogrio
import pyogrio.raw
import rasterio
from rasterio.features import geometry_mask
from rasterio.windows import Window
from pyproj import Transformer
from shapely import from_wkb
from shapely.geometry import box, Polygon
from shapely.ops import transform, unary_union

from .config import Config, concepts, load_dictionary, sha, write_json
from . import features


def add_arguments(parser):
    parser.add_argument('--input', required=True, help='Source RGB/RGBNIR GeoTIFF; uses the RGB bands')
    parser.add_argument('--out', required=True, help='New output directory in the standard --objects format')
    inputs=parser.add_mutually_exclusive_group()
    inputs.add_argument('--classification', help='Completed classify or classify-fast tile product directory')
    inputs.add_argument('--classification-manifest', help='JSON list of saved fast tile IDs/product directories covering the requested area')
    parser.add_argument('--dictionary', help='Class dictionary; required for classify-fast, read from summary for standard results')
    size = parser.add_mutually_exclusive_group()
    size.add_argument('--object-region-px', type=int, help='Target SLIC width in source pixels (default 28)')
    size.add_argument('--object-region-m', type=float, help='Target SLIC width in metres')
    parser.add_argument('--object-compactness', type=float, default=12.)
    parser.add_argument('--object-block', type=int, default=2048, help='Processing block width; 0 processes the whole image without internal block seams')
    parser.add_argument('--object-purity', type=float, default=.8)
    parser.add_argument('--boundary', help='Optional polygon file defining the area to segment')
    parser.add_argument('--boundary-layer', help='Layer in a multi-layer boundary file')
    parser.add_argument('--plot-id', type=int, help='One QC review-unit ID, e.g. a parcel ID; otherwise use standard 25 m plots')
    parser.add_argument('--local-work', help='Stage inputs and outputs locally, verify publication, then remove local staging')
    parser.add_argument('--wall-seconds', type=int, default=5400)


def run_cli(args):
    cfg = Config(objects=True, object_region_px=args.object_region_px if args.object_region_px is not None else 28,
                 object_compactness=args.object_compactness, object_block=args.object_block,
                 object_purity=args.object_purity, wall_seconds=args.wall_seconds)
    result = generate_objects(args.input, args.out, classification=args.classification,
                              dictionary=args.dictionary, config=cfg,
                              region_m=args.object_region_m, boundary=args.boundary,
                              boundary_layer=args.boundary_layer, plot_id=args.plot_id,
                              local_work=args.local_work,classification_manifest=args.classification_manifest)
    print(json.dumps(result, indent=2))
    return result


def _records(path, layer=None):
    meta, _, geometries, columns = pyogrio.raw.read(path, layer=layer)
    rows = []
    for i, geometry in enumerate(geometries):
        if geometry is None:
            raise ValueError(f'{path}: null geometry')
        row = {name: values[i].item() if isinstance(values[i], np.generic) else values[i]
               for name, values in zip(meta['fields'], columns)}
        row['geometry'] = from_wkb(geometry)
        rows.append(row)
    return rows, rasterio.crs.CRS.from_user_input(meta['crs'])


def _offset(raster, source):
    affine = ~raster.transform * source.transform
    if raster.crs != source.crs or not np.allclose(
            [affine.a, affine.b, affine.d, affine.e], [1, 0, 0, 1], atol=1e-9, rtol=0):
        raise ValueError('Saved classification and source must have the same CRS and pixel grid')
    if not np.allclose([affine.c, affine.f], np.rint([affine.c, affine.f]), atol=1e-5, rtol=0):
        raise ValueError('Saved classification and source pixels are not aligned')
    col, row = int(round(affine.c)), int(round(affine.f))
    if col < 0 or row < 0 or col + source.width > raster.width or row + source.height > raster.height:
        raise ValueError('Saved classification does not cover the source image')
    return col, row


def _input(classification, dictionary, src, project):
    """Adapt saved features into the existing standard exporter fields."""
    root = Path(classification).resolve() if classification else None
    saved = {}
    kind, rows, mask, cover = 'imagery_only', [], None, None
    if root:
        gpkg = root / 'classification.gpkg'
        layers = set(pyogrio.list_layers(gpkg)[:, 0])
        if 'features' in layers:
            kind = 'standard'
            saved = json.loads((root / 'summary.json').read_text())
            if saved.get('state') != 'complete':
                raise ValueError('The input standard classification is not complete')
            rows, crs = _records(gpkg, 'features')
            files = sorted((root / 'features').glob('*.tif'))
            mask = files[0] if files else None
        elif 'observed_features' in layers:
            kind = 'fast'
            if not (root / 'complete.json').is_file():
                raise ValueError('The input fast tile has no completion record')
            if not dictionary:
                raise ValueError('--dictionary is required for classify-fast inputs')
            rows, crs = _records(gpkg, 'observed_features')
            mask = cover = root / 'classes.tif'
        else:
            raise ValueError('Input must contain standard features or fast observed_features')
        if crs != src.crs:
            raise ValueError('Saved feature CRS differs from the source image')
        if mask:
            with rasterio.open(mask) as raster:
                _offset(raster, src)
        elif saved.get('input'):
            info = saved['input']
            if info.get('width') != src.width or info.get('height') != src.height or not np.allclose(info['transform'], list(src.transform), atol=1e-9, rtol=0):
                raise ValueError('Empty standard results must match the source image grid')
    definition = load_dictionary(dictionary) if dictionary else saved.get('dictionary') or load_dictionary()
    types = concepts(definition)
    names = {t['class_id']: t['class_name'] for t in types}
    if kind == 'fast':
        with rasterio.open(cover) as raster:
            if raster.count != 1 or not np.issubdtype(np.dtype(raster.dtypes[0]), np.integer):
                raise ValueError('Saved cover must be a single-band integer class raster')
            recorded = json.loads(raster.tags().get('class_names', '{}'))
            if recorded and any(names.get(int(k)) != v for k, v in recorded.items() if int(k)):
                raise ValueError('Dictionary class IDs/names differ from the saved fast classification')
    footprint = box(*src.bounds)
    output = []
    seen = set()
    for row in rows:
        geometry = row['geometry']
        if geometry.is_empty or not geometry.is_valid:
            raise ValueError('Saved feature geometry is empty or invalid; no repair is performed')
        if not geometry.intersects(footprint):
            continue
        # Preserve saved feature geometry and identity; SLIC regions are new objects.
        cid = int(row['class_id'])
        if cid not in names:
            raise ValueError(f'Saved feature class {cid} is absent from dictionary')
        if kind == 'standard':
            if row['class_name'] != names[cid]:
                raise ValueError('Dictionary disagrees with saved feature labels')
            record = row
        else:
            record = dict(feature_id=int(row['object_id']), class_id=cid, class_name=names[cid],
                          types='[]', concept_ids='[]', prompts='[]', score=float(row['score']),
                          observation_count=int(row['observations']),
                          area_m2=project(geometry).area, geometry=geometry)
        if record['feature_id'] <= 0 or record['feature_id'] in seen:
            raise ValueError('Saved feature IDs must be unique positive integers')
        seen.add(record['feature_id'])
        output.append(record)
    return kind, definition, types, output, mask, cover, saved


def generate_objects(source, out, *, classification=None, dictionary=None, config=None,
                     region_m=None, boundary=None, boundary_layer=None, plot_id=None,
                     local_work=None,classification_manifest=None):
    """Write the standard features/objects package using saved predictions only."""
    if classification_manifest and classification:
        raise ValueError('Choose classification or classification_manifest')
    if local_work and classification_manifest:
        raise ValueError('For a classification manifest, stage the parcel inputs locally before calling objects')
    if local_work:
        return _staged(source, out, classification, dictionary, config, region_m,
                       boundary, boundary_layer, plot_id, local_work)
    from .pipeline import profile
    from .objects import export
    from .deliverables import overview
    from .raster import native_gsd
    started = time.monotonic()
    source, out = Path(source).resolve(), Path(out).resolve()
    work = out.with_name(out.name + '.work')
    if out.exists() or work.exists():
        raise FileExistsError('Use a new output directory; existing outputs are preserved')
    cfg = dataclasses.replace(config or Config(), objects=True)
    if dictionary:
        cfg.dictionary = str(Path(dictionary).resolve())
    if cfg.object_region_px is None:
        cfg.object_region_px = 28
    if boundary_layer and not boundary:
        raise ValueError('--boundary-layer requires --boundary')
    if plot_id is not None and (isinstance(plot_id, bool) or not isinstance(plot_id, int)):
        raise ValueError('plot_id must be an integer')
    with rasterio.open(source) as src:
        if src.crs is None:
            raise ValueError('Source GeoTIFF needs a CRS')
        gsd = native_gsd(src)
        if region_m is not None:
            if not math.isfinite(region_m) or region_m <= 0:
                raise ValueError('Object width in metres must be finite and positive')
            cfg.object_region_px = max(2, round(region_m / (sum(gsd) / 2)))
        cfg.validate_objects()
        project, area_crs = features.metric_projection(src)
        boundary_geometry = None
        if boundary:
            boundary_rows, crs = _records(boundary, boundary_layer)
            if not boundary_rows or any(r['geometry'].geom_type not in ('Polygon', 'MultiPolygon') or not r['geometry'].is_valid for r in boundary_rows):
                raise ValueError('Boundary must contain valid polygons')
            boundary_geometry = unary_union([r['geometry'] for r in boundary_rows])
            if crs != src.crs:
                converter = Transformer.from_crs(crs, src.crs, always_xy=True)
                boundary_geometry = transform(converter.transform, boundary_geometry)
            footprint = Polygon([src.transform*p for p in
                                 [(0,0),(src.width,0),(src.width,src.height),(0,src.height)]])
            if not footprint.covers(boundary_geometry):
                raise ValueError('Source imagery must fully cover the requested boundary')
        if classification_manifest:
            from .object_inputs import prepare
            work.mkdir(parents=True)
            footprint=boundary_geometry if boundary_geometry is not None else box(*src.bounds)
            kind,definition,types,feature_rows,mask,cover,saved=prepare(
                classification_manifest,dictionary,src,project,footprint,work,cfg.bands)
        else:
            kind, definition, types, feature_rows, mask, cover, saved = _input(classification, dictionary, src, project)
        info = dict(width=src.width, height=src.height, crs=src.crs.to_wkt(),
                    transform=list(src.transform), native_ground_gsd_m=gsd)
    out.mkdir(parents=True)
    work.mkdir(exist_ok=True)
    timings = {'prepare_saved_inputs_seconds':saved['seconds']} if classification_manifest else {}
    summary = dict(schema='features_objects_v1', state='started', source=str(source),
                   working_directory=None, configuration=cfg.asdict(), input=info,
                   area_crs=area_crs, dictionary=definition,
                   inference={'performed': False}, classification_input=str(Path(classification).resolve()) if classification else None,
                   classification_input_kind=kind,
                   classification_manifest=str(Path(classification_manifest).resolve()) if classification_manifest else None,
                   operation='objects', requested_region_m=region_m,
                   boundary=str(Path(boundary).resolve()) if boundary else None,
                   boundary_layer=boundary_layer, plot_id=plot_id)
    deadline = started + cfg.wall_seconds
    def budget():
        if time.monotonic() >= deadline:
            raise TimeoutError('Object generation exceeded the time allowance')
    try:
        stage = time.perf_counter()
        valid_pixels = 0
        with rasterio.open(source) as src, ExitStack() as stack:
            reference = stack.enter_context(rasterio.open(mask)) if mask else None
            offset = _offset(reference, src) if reference else (0, 0)
            vf = stack.enter_context(rasterio.open(work/'valid.tif', 'w', **profile(src, dtype='uint8')))
            ex = stack.enter_context(rasterio.open(work/'executed.tif', 'w', **profile(src, dtype='uint8')))
            for _, window in vf.block_windows(1):
                budget()
                rgb = src.read(cfg.bands, window=window, masked=True)
                valid = (~np.ma.getmaskarray(rgb)).all(0) & np.isfinite(rgb.data).all(0)
                valid &= src.dataset_mask(window=window) > 0
                if reference:
                    rw = Window(window.col_off+offset[0], window.row_off+offset[1], window.width, window.height)
                    valid &= reference.dataset_mask(window=rw) > 0
                if boundary_geometry is not None:
                    valid &= geometry_mask([boundary_geometry], out_shape=valid.shape,
                                           transform=src.window_transform(window), invert=True)
                valid_pixels += int(valid.sum())
                vf.write(valid.astype('uint8'), 1, window=window)
                ex.write(valid.astype('uint8'), 1, window=window)
        if not valid_pixels:
            raise ValueError('No valid pixels in the requested area')
        timings['prepare_mask_seconds'] = time.perf_counter()-stage
        stage = time.perf_counter()
        statistics = features.export(feature_rows, source, out, work, budget)
        timings['feature_export_seconds'] = time.perf_counter()-stage
        stage = time.perf_counter()
        object_rows, object_statistics = export(source, out, work, cfg, types, feature_rows,
                                                project, budget, class_raster=cover, plot_id=plot_id)
        if object_statistics['pixel_count'] != valid_pixels:
            raise RuntimeError('SLIC objects do not cover every valid requested pixel')
        timings['object_export_seconds'] = time.perf_counter()-stage
        timings.update(object_statistics['timings'])
        stage = time.perf_counter()
        overview(source, out, work, cfg, types, feature_rows, object_rows, budget)
        timings['overview_seconds'] = time.perf_counter()-stage
        stats = {r['class_id']: r for r in statistics}
        for t in types:
            stats.setdefault(t['class_id'], dict(class_id=t['class_id'], class_name=t['class_name'],
                                                 features=0, covered_pixels=0, raster=None))
        summary.update(state='complete', feature_count=len(feature_rows),
                       feature_observation_count=sum(r['observation_count'] for r in feature_rows),
                       classes=[stats[k] for k in sorted(stats)], objects=object_statistics,
                       coverage={'valid_pixels': valid_pixels, 'object_pixels': object_statistics['pixel_count']},
                       output_grid={'description':'Source grid and CRS; invalid/outside pixels have ID 0',
                                    'ground_gsd_m':gsd},
                       meanings={'features':'Saved SAM3 feature geometries and IDs; fast object_id maps to feature_id.',
                                 'objects':'Standard SLIC review objects; labels are proposals.',
                                 'object_features':'Positive-area intersections with saved features.',
                                 'feature_rasters':'Band 1 peak score; band 2 feature_id, both float64.'},
                       provenance={'source_sha256':sha(source),
                                   'classification_geopackage_sha256':sha(Path(classification)/'classification.gpkg') if classification else None,
                                   'code_sha256':{name:sha(Path(__file__).with_name(name)) for name in ('object_command.py','object_inputs.py','objects.py','features.py','config.py','deliverables.py','raster.py')},
                                   'originals_preserved':True})
        if kind in ('fast','fast_manifest'):
            summary['feature_metadata'] = 'Fast exports lack per-feature prompt/concept strings; their standard fields are empty JSON lists.'
        if classification_manifest:
            summary['saved_input_preparation']=saved
            for name,target in [('prepared_classes.tif','classes.tif'),('source_features.csv','source_features.csv')]:
                (work/name).replace(out/target)
        shutil.rmtree(work)
    except Exception as exc:
        summary.update(state='inconclusive_execution', error=f'{type(exc).__name__}: {exc}', working_directory=str(work))
        raise
    finally:
        summary.update(seconds=time.monotonic()-started, timings=timings,
                       output_sha256={str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file() and p.name!='summary.json'})
        write_json(out/'summary.json', summary)
    return summary


def _staged(source, out, classification, dictionary, config, region_m, boundary, boundary_layer, plot_id, local_work):
    """Use the existing verified copy routine; retain local files on failure."""
    from .staging import copy_verified
    target = Path(out).resolve()
    if target.exists():
        raise FileExistsError('Use a new output directory')
    local_work = Path(local_work).resolve()
    local_work.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='objects-', dir=local_work))
    started = time.monotonic()
    def copy_raster(src, dst):
        copy_verified(src, dst)
        for suffix in ('.msk', '.aux.xml'):
            sidecar = Path(str(src)+suffix)
            if sidecar.exists():
                copy_verified(sidecar, Path(str(dst)+suffix))
    try:
        local_source = stage/'input'/Path(source).name
        copy_raster(Path(source), local_source)
        local_class = None
        if classification:
            local_class = stage/'classification'
            original = Path(classification)
            for name in ('classification.gpkg', 'classes.tif', 'summary.json', 'complete.json'):
                path = original/name
                if path.exists():
                    copy_raster(path, local_class/name)
            for path in sorted((original/'features').glob('*.tif')):
                copy_raster(path, local_class/'features'/path.name)
        staged_seconds = time.monotonic()-started
        result = generate_objects(local_source, stage/'output', classification=local_class,
                                  dictionary=dictionary, config=config, region_m=region_m,
                                  boundary=boundary, boundary_layer=boundary_layer, plot_id=plot_id)
        result['source'] = str(Path(source).resolve())
        result['classification_input'] = str(Path(classification).resolve()) if classification else None
        result['timings']['stage_inputs_seconds'] = staged_seconds
        target.mkdir(parents=True)
        published = time.monotonic()
        for name, digest in result['output_sha256'].items():
            copy_verified(stage/'output'/name, target/name, digest)
        result['timings']['publish_seconds'] = time.monotonic()-published
        result['seconds'] = time.monotonic()-started
        write_json(stage/'output/summary.json', result)
        copy_verified(stage/'output/summary.json', target/'summary.json')
    except Exception:
        print(f'Object generation failed; local files retained at {stage}', flush=True)
        raise
    shutil.rmtree(stage)
    return result
