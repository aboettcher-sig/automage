"""Configuration for the tested coarse-to-fine application."""
import argparse
import json
import math
import re
from pathlib import Path

from automage.config import Config, load_dictionary

PRESETS = Path(__file__).resolve().parent / 'presets'


def add_arguments(parser):
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument('--input', dest='image', help='One registered row_column GeoTIFF')
    sources.add_argument('--manifest', dest='images', help='JSON list of {id, source} tiles')
    parser.add_argument('--scene-id', help='Output name for a single input')
    parser.add_argument('--out', dest='publish', required=True, help='New published output directory')
    parser.add_argument('--local-work', dest='output', required=True, help='New local scratch directory')
    parser.add_argument('--model', default=Config.model)
    parser.add_argument('--fine-dictionary', default=str(PRESETS / 'dictionary_fine.json'))
    parser.add_argument('--context-dictionary', default=str(PRESETS / 'dictionary_context.json'))
    parser.add_argument('--io-workers', type=int, default=4)
    parser.add_argument('--cache-gib', type=float, default=8)
    parser.add_argument('--cpu-threads', type=int, default=4)
    parser.add_argument('--object-workers', type=int, default=8)
    parser.add_argument('--archive-workers', type=int, default=2)
    parser.add_argument('--prepared-inputs', help='Optional existing data/ context cache; never predictions')
    parser.add_argument('--sequential', action='store_true', help='Finish delivery before starting the next tile')
    parser.add_argument('--keep-local', action='store_true', help='Retain local inputs and products after delivery')
    parser.add_argument('--policy', default=str(PRESETS / 'policy.json'), help='Window policy JSON, including optional class roles')
    return parser


def parser():
    return add_arguments(argparse.ArgumentParser(description=__doc__))


def validate(args):
    """Reject unsupported inputs before staging or starting the model."""
    for key in ('io_workers', 'cpu_threads', 'object_workers', 'archive_workers'):
        if getattr(args, key) < 1:
            raise ValueError(f'{key} must be positive')
    if not math.isfinite(args.cache_gib) or args.cache_gib <= 0:
        raise ValueError('cache_gib must be finite and positive')
    if not args.model or not (Path(args.model) / 'config.json').is_file():
        raise ValueError('Provide a local SAM3 model directory containing config.json and weights')
    for kind in ('fine', 'context'):
        value = load_dictionary(getattr(args, kind + '_dictionary'))
        if not value['classes'] or (kind == 'fine' and len(value['classes']) > 255):
            raise ValueError('Use 1–255 fine cover slots and a nonempty context dictionary')
        entries = [p for c in value['classes'] if kind == 'context' or c.get('role', 'cover') == 'cover'
                   for t in c['types'] for p in t['prompts']]
        if not entries or any(not isinstance(p, str) or not p.strip() for p in entries):
            raise ValueError(f'{kind} dictionary must contain nonempty text prompts')
    policy = json.loads(Path(args.policy).read_text())
    if policy.get('fusion') != 'coherent_view':
        raise ValueError('The fast fusion implementation requires fusion=coherent_view')
    if policy.get('guided_views', 0):
        raise ValueError('The packaged window runner uses unguided views; set guided_views=0')
    version = policy.get('version', '')
    if not version or version in ('.', '..') or Path(version).name != version:
        raise ValueError('Policy version must be a single filename stem')
    if not isinstance(policy.get('native_budget'), int) or policy['native_budget'] < 0:
        raise ValueError('Policy native_budget must be a nonnegative integer')
    for key in ('dense_score', 'dense_margin', 'agreement_score'):
        if not 0 <= policy[key] <= 1:
            raise ValueError(f'{key} must be between zero and one')
    rules = policy.get('multiscale', {})
    for key, value in [('detection_threshold', rules.get('detection_threshold', .5)),
                       ('context_detection_threshold', rules.get('context_detection_threshold', .5)),
                       *rules.get('class_thresholds', {}).items()]:
        if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value < 1:
            raise ValueError(f'Detection confidence for {key} must be in [0, 1)')
    budget = rules.get('detail_budget', policy['native_budget'])
    if not isinstance(budget, int) or budget < 0:
        raise ValueError('multiscale detail_budget must be a nonnegative integer')
    root, destination = Path(args.output).resolve(), Path(args.publish).resolve()
    if root == destination or root in destination.parents or destination in root.parents:
        raise ValueError('Local staging and publication must be separate directories')
    for path in (root, destination):
        if path.exists() and (not path.is_dir() or any(path.iterdir())):
            raise ValueError(f'Choose an empty output directory: {path}')
    if args.images:
        if args.scene_id:
            raise ValueError('--scene-id applies only to --input')
        manifest = Path(args.images).resolve()
        items = json.loads(manifest.read_text())
        base = manifest.parent
    else:
        items = [{'source': args.image, 'id': args.scene_id or Path(args.image).stem}]
        base = Path.cwd()
    if not isinstance(items, list) or not items:
        raise ValueError('Provide a nonempty list of source tiles')
    normalized, seen = [], set()
    for item in items:
        item = {'source': item} if isinstance(item, str) else dict(item)
        source = (base / item['source']).resolve()
        name = item.get('id', source.stem)
        if not isinstance(name, str) or not name or name in ('.', '..') or Path(name).name != name:
            raise ValueError('Scene IDs must be single directory names')
        if name in seen:
            raise ValueError('Scene IDs must be unique')
        if not re.match(r'^\d+_\d+.*\.tif$', source.name) or not source.is_file():
            raise ValueError(f'Expected an existing registered row_column .tif: {source}')
        seen.add(name)
        normalized.append({**item, 'source': str(source), 'id': name})
    return normalized


def validate_grid(ds):
    """The adopted scheduler operates on the two tested source-tile families."""
    if ds.shape != (4000, 4000) or ds.count < 3:
        raise ValueError('Fast classification requires 4000 x 4000 source tiles with RGB bands 1–3')
    tf = ds.transform
    if not ds.crs or not ds.crs.is_projected or tf.b or tf.d or tf.a <= 0 or tf.e >= 0:
        raise ValueError('Fast classification requires a projected, north-up grid')
    if not math.isclose(tf.a, -tf.e, rel_tol=1e-4):
        raise ValueError('Fast classification requires square source pixels')
    gsd = tf.a * ds.crs.linear_units_factor[1]
    if not .06 <= gsd <= .15:
        raise ValueError('The packaged policy supports approximately 7–14 cm source imagery')
    return gsd
