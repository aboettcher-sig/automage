"""Integration invariants for the accelerated application, without GPU inference."""
import hashlib
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from automage.fast.options import PRESETS, parser, validate
from automage.fast.probability_codec import encode, read
from automage.fast.storage import Publisher, cleanup_scene, npz_fast
from automage.fast.class_metadata import annotate_class_raster


def test_probability_archive_retains_every_half_bit_and_detects_corruption(tmp_path):
    rng = np.random.default_rng(41)
    probabilities = rng.random((3, 32, 40)).astype('float16')
    probabilities[0, 0, :3] = [0, 1, np.nan]
    probabilities[0, 1, :3].view('uint16')[:] = [1, 0x7e01, 0x8000]
    base = rng.random((3, 8, 10)).astype('float16')
    encoded = encode(probabilities, base)
    path = tmp_path / 'scores.npz'
    npz_fast(path, **encoded)
    assert np.array_equal(read(path).view('uint16'), probabilities.view('uint16'))
    encoded['probability_residual'][0, 3, 3] ^= 1
    npz_fast(path, **encoded)
    with pytest.raises(ValueError, match='checksum'):
        read(path)


def test_publication_checksums_and_cleanup_gate(tmp_path):
    local, server = tmp_path / 'local', tmp_path / 'server'
    folder = local / 'products/window/tile'
    folder.mkdir(parents=True)
    product = folder / 'classes.tif'
    product.write_bytes(b'classification test bytes')
    with pytest.raises(RuntimeError, match='unpublished'):
        cleanup_scene(local, 'tile', {})
    publisher = Publisher(local, server)
    try:
        publisher.submit(product)
        publisher.finish()
        record = publisher.records['products/window/tile/classes.tif']
        assert record['sha256'] == hashlib.sha256(product.read_bytes()).hexdigest()
        cleanup_scene(local, 'tile', publisher.records)
        assert not folder.exists()
        assert (server / 'products/window/tile/classes.tif').read_bytes() == b'classification test bytes'
    finally:
        publisher.close()


def test_class_table_names_counts_and_reserved_slots(tmp_path):
    path = tmp_path / 'classes.tif'
    values = np.array([[0, 1, 2], [15, 15, 0]], dtype='uint8')
    valid = np.array([[1, 1, 1], [1, 1, 0]], dtype=bool)
    with rasterio.open(path, 'w', driver='GTiff', width=3, height=2, count=1,
                       dtype='uint8', crs='EPSG:6428', transform=from_origin(10, 20, .22, .22)) as ds:
        ds.write(values, 1)
        ds.write_mask(valid.astype('uint8') * 255)
        ds.write_colormap(1, {i: (i, i, i, 255) for i in range(17)})
    auxiliary = annotate_class_raster(path, PRESETS / 'dictionary_fine.json')
    assert auxiliary.read_bytes().startswith(b'<PAMDataset>')
    rows = ET.parse(auxiliary).findall('.//GDALRasterAttributeTable/Row')
    table = {int(r[0].text): [c.text for c in r] for r in rows}
    assert len(table) == 14
    assert set(table).isdisjoint({13, 14, 16})
    assert table[15][1:3] == ['open water', '2']
    assert table[0][2] == '1'
    with rasterio.open(path) as ds:
        assert np.array_equal(ds.read(1), values)
        assert ds.descriptions == ('Cover class',)
        assert json.loads(ds.tags()['class_names'])['15'] == 'open water'


def test_configuration_accepts_different_class_count_and_order(tmp_path):
    fine = {'classes': [
        {'name': 'water', 'types': [{'id': 'w', 'prompts': ['water']}]},
        {'name': 'roof', 'types': [{'id': 'r', 'prompts': ['roof', 'building roof']}]}]}
    context = {'classes': [{'name': 'neighborhood', 'types': [{'id': 'n', 'prompts': ['neighborhood']}]}]}
    for kind, dictionary in [('fine', fine), ('context', context)]:
        (tmp_path / f'dictionary_{kind}.json').write_text(json.dumps(dictionary))
    policy = json.loads((PRESETS / 'policy.json').read_text())
    policy['class_roles'] = {'fine': {'small_feature_priority': ['roof']}}
    policy['context_compatibility'] = {'neighborhood': ['roof']}
    policy_path = tmp_path / 'policy.json'
    policy_path.write_text(json.dumps(policy))
    source = tmp_path / '001_002.tif'
    source.write_bytes(b'header is checked after staging')
    args = parser().parse_args(['--input', str(source), '--out', str(tmp_path / 'server'),
        '--local-work', str(tmp_path / 'scratch'), '--fine-dictionary', str(tmp_path / 'dictionary_fine.json'),
        '--context-dictionary', str(tmp_path / 'dictionary_context.json'), '--policy', str(policy_path)])
    assert validate(args)[0]['id'] == '001_002'
    assert not Path(args.output).exists()
    # Exercise actual class allocation, names, roles and object compatibility in
    # an isolated run, not just a parser accepting ignored dictionary options.
    env = {**os.environ, 'AUTOMAGE_RUN_ROOT': str(tmp_path), 'AUTOMAGE_POLICY': str(policy_path)}
    code = '''
from automage.fast.common import NCLASS,CONTEXT_CLASSES,PALETTE,role_ids,entries
from automage.fast.objects import compatible
from automage.fast.engine import fields
import numpy as np
assert NCLASS==3 and CONTEXT_CLASSES==2 and PALETTE.shape==(3,3)
assert role_ids('small_feature_priority')==[2]
assert [e['class_id'] for e in entries('fine')]==[1,2,2]
assert compatible('neighborhood',2) and not compatible('neighborhood',1)
r={'entries':entries('context'),'probabilities':np.full((1,1008,1008),.2,'float16'),
   'presence':[1.],'records':[],'masks':[]}
assert fields(r,'context')[0].shape==(2,1008,1008)
'''
    subprocess.run([sys.executable, '-c', code], env=env, check=True)


@pytest.mark.parametrize('key,value', [('scene_id', '../escape'), ('cpu_threads', 0), ('cache_gib', float('nan'))])
def test_invalid_options_fail_without_creating_run(tmp_path, key, value):
    source = tmp_path / '001_002.tif'
    source.touch()
    args = parser().parse_args(['--input', str(source), '--out', str(tmp_path / 'server'),
                              '--local-work', str(tmp_path / 'scratch')])
    setattr(args, key, value)
    with pytest.raises(ValueError):
        validate(args)
    assert not (tmp_path / 'scratch').exists()


def test_default_roles_retain_original_policy_meanings():
    from automage.fast.common import role_ids
    from automage.fast.objects import compatible
    assert role_ids('small_feature_priority') == [1, 2, 3, 4]
    assert role_ids('broad_object_probe') == [1, 7, 8, 9, 10, 15]
    assert role_ids('separate_mask_parts') == [1, 5, 6, 11, 12]
    assert role_ids('subdivide_at_roads', 'context') == list(range(1, 9))
    assert [i for i in range(1, 17) if compatible('road', i)] == [2, 3, 4, 8, 9, 11]


def test_vector_export_builds_its_indexes_once(tmp_path):
    import sqlite3
    from types import SimpleNamespace
    from shapely.geometry import box
    from automage.fast.objects import export_vectors
    from automage.fast import objects
    # The class dictionary is read from the run, as in a published application.
    original_root = objects.ROOT
    objects.ROOT = tmp_path
    (tmp_path / 'dictionary_fine.json').write_bytes((PRESETS / 'dictionary_fine.json').read_bytes())
    ids = np.array([[1, 1], [1, 0]], dtype='uint32')
    scene = SimpleNamespace(gsd=.1, tf=from_origin(10, 20, .1, .1), width=2, height=2,
                            ds=SimpleNamespace(crs=rasterio.crs.CRS.from_epsg(32613)))
    meta = {1: {'class_id': 1, 'source': 'observed', 'observations': 1}}
    observed = {1: {'class_id': 1, 'score': .9, 'geometry': box(0, 0, 2, 2),
                    'group_only': False, 'children': [], 'observations': [{}]}}
    try:
        result = export_vectors(tmp_path, scene, ids, ids.astype('uint8'), meta, observed, [], [])
        assert result['vector_pixels'] == 3
        with sqlite3.connect(tmp_path / 'classification.gpkg') as db:
            assert db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
            for layer, count in [('objects', 1), ('observed_features', 1), ('context', 0)]:
                column = db.execute('SELECT column_name FROM gpkg_geometry_columns WHERE table_name=?', (layer,)).fetchone()[0]
                assert db.execute(f'SELECT COUNT(*) FROM rtree_{layer}_{column}').fetchone()[0] == count
    finally:
        objects.ROOT = original_root


def test_multiscale_default_prompt_routing_and_family_evidence(tmp_path):
    env = {**os.environ, 'AUTOMAGE_RUN_ROOT': str(tmp_path)}
    for kind in ['fine', 'context']:
        (tmp_path / f'dictionary_{kind}.json').write_bytes((PRESETS / f'dictionary_{kind}.json').read_bytes())
    subprocess.run([sys.executable, '-c', '''
import numpy as np
from automage.fast.multiscale import route_entries, filter_result, fields
assert [len(route_entries('fine',r)) for r in [1.,.3,.1]]==[16,37,32]
a=route_entries('fine',1.)
assert a[0]['prompt']=='building' and a[0]['class_id']==1
assert next(e for e in a if e['prompt']=='water')['detection_threshold']==.25
assert next(e for e in route_entries('fine',.3) if e['prompt']=='tennis court')['detection_threshold']==.7
g=next(e for e in a if e['prompt']=='vegetated ground')
assert g['class_id']==0 and g['family_support']=='vegetation'
r={'entries':[g], 'probabilities':np.full((1,1008,1008),.75,'float16'),
   'presence':[1.], 'records':[], 'masks':np.empty((0,1008,126),'uint8')}
p,s=fields(r)
assert (p[9]==.75).all() and not p[7].any() and not p[0].any()
# No instance survives, but its continuous semantic evidence is retained.
e=next(e for e in a if e['prompt']=='water')
r['records']=[{**e,'score':.2}];r['masks']=np.ones((1,1008,126),'uint8')
original=r['probabilities'].copy();filter_result(r,[e])
assert not r['records'] and np.array_equal(r['probabilities'],original)
'''], env=env, check=True)


def test_multiscale_custom_dictionary_and_named_identity_rules(tmp_path):
    fine = {'classes': [
        {'name': 'water', 'types': [{'id': 'w', 'prompts': ['water']}]},
        {'name': 'solar array', 'types': [{'id': 's', 'prompts': ['solar panel']}]},
        {'name': 'roof', 'types': [{'id': 'r', 'prompts': ['roof']}]}]}
    (tmp_path/'dictionary_fine.json').write_text(json.dumps(fine))
    (tmp_path/'dictionary_context.json').write_bytes((PRESETS/'dictionary_context.json').read_bytes())
    policy=json.loads((PRESETS/'policy.json').read_text())
    policy['class_roles']['fine']['water']=['water']
    policy['multiscale']['class_thresholds']={'water':.2,'solar array':.8}
    (tmp_path/'policy.json').write_text(json.dumps(policy))
    env={**os.environ,'AUTOMAGE_RUN_ROOT':str(tmp_path),'AUTOMAGE_POLICY':str(tmp_path/'policy.json')}
    subprocess.run([sys.executable,'-c','''
import numpy as np
from automage.fast.multiscale import route_entries, threshold
from automage.fast.identities import identities
assert threshold(1)==.2 and threshold(2)==.8
for scale in [1.,.3,.1]:
 e=route_entries('fine',scale)
 assert any(x['prompt']=='solar panel' and x['class_id']==2 for x in e)
 assert all(x['class_id']<=3 for x in e)
c=np.array([[1,1,0,1],[1,0,0,1]],'uint8')
ids,meta=identities(c,{},np.zeros((*c.shape,3),'uint8'),workers=1)
assert len(meta)==2 and ids[0,0]==ids[1,0] and ids[0,3]==ids[1,3]
assert ids[0,0]!=ids[0,3] and all(m['class_id']==1 for m in meta.values())
'''],env=env,check=True)


def test_grouped_geometry_preserves_masks_and_skips_outside_only(tmp_path, monkeypatch):
    from automage.fast import geometry
    from shapely.geometry import box
    folder=tmp_path/'raw/tile/view';folder.mkdir(parents=True)
    metadata={'rect':[-10,0,1008,1008],'kind':'fine'}
    (folder/'complete.json').write_text(json.dumps(metadata))
    masks=[];records=[]
    for rect in [(0,0,20,20),(12,4,28,24),(0,40,5,45)]:
        l,t,r,b=rect;a=np.zeros((1008,1008),'uint8');a[t:b,l:r]=1
        masks.append(np.packbits(a,axis=1));records.append({'bbox':rect,'class_id':1,'score':.9,'prompt':'building','truncated':False})
    monkeypatch.setattr(geometry,'load_result',lambda path:{'records':records,'masks':masks})
    rows=geometry.observations([folder])
    found={row['mask']:row['geometry'] for row in rows}
    assert set(found)=={0,1}
    assert found[0].equals(box(-10,0,10,20))
    assert found[1].equals(box(2,4,18,24))


@pytest.mark.parametrize('invalid', [-.1, 1., float('nan')])
def test_multiscale_confidence_rejected_before_staging(tmp_path, invalid):
    policy=json.loads((PRESETS/'policy.json').read_text())
    policy['multiscale']['class_thresholds']['turf']=invalid
    path=tmp_path/'policy.json';path.write_text(json.dumps(policy))
    source=tmp_path/'001_002.tif';source.touch()
    args=parser().parse_args(['--input',str(source),'--out',str(tmp_path/'server'),
                             '--local-work',str(tmp_path/'local'),'--policy',str(path)])
    with pytest.raises(ValueError,match='Detection confidence'):
        validate(args)
    assert not (tmp_path/'local').exists()
