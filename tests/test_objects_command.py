import dataclasses
import json
import sqlite3
from pathlib import Path

import numpy as np
import pyogrio
import pytest
import rasterio
from rasterio.features import geometry_mask, rasterize
from shapely.geometry import box
from shapely.ops import unary_union

from automage.cli import main
from automage.config import sha
from automage.features import write_layer
from automage.object_command import generate_objects
from automage.pipeline import classify
from test_deliverables import fixture, Model, read_layer


def schema(path):
    with sqlite3.connect(path) as db:
        return {name: db.execute(f'PRAGMA table_info({name})').fetchall()
                for name in ('features','objects','object_features','polygon_qc_keys')}


def fail_inference(*args, **kwargs):
    raise AssertionError('Objects must never run inference')


def test_same_standard_schema_geometry_labels_and_links(tmp_path, monkeypatch):
    source, cfg = fixture(tmp_path)
    standard = tmp_path/'standard'
    classify(source, standard, cfg, model=Model())
    before = {p: sha(p) for p in standard.rglob('*') if p.is_file()}
    monkeypatch.setattr('automage.pipeline._classify_diagnostics', fail_inference)
    out = tmp_path/'objects_only'
    summary = generate_objects(source, out, classification=standard, config=cfg)
    assert summary['inference'] == {'performed': False}
    assert summary['state'] == 'complete'
    assert {p.name for p in standard.iterdir()} == {p.name for p in out.iterdir()}
    assert schema(standard/'classification.gpkg') == schema(out/'classification.gpkg')
    for name in ('features','objects'):
        first, second = read_layer(standard/'classification.gpkg',name), read_layer(out/'classification.gpkg',name)
        assert len(first) == len(second)
        assert all(a.equals(b) for a,b in zip(first,second))
    with sqlite3.connect(standard/'classification.gpkg') as a, sqlite3.connect(out/'classification.gpkg') as b:
        for table in ('objects','features','object_features','polygon_qc_keys'):
            assert a.execute(f'SELECT * FROM {table}').fetchall() == b.execute(f'SELECT * FROM {table}').fetchall()
    for path in [Path('objects.tif'), *[p.relative_to(standard) for p in (standard/'features').glob('*.tif')]]:
        with rasterio.open(standard/path) as a, rasterio.open(out/path) as b:
            assert np.array_equal(a.read(), b.read())
            assert a.descriptions == b.descriptions
            assert a.crs == b.crs and a.transform == b.transform
            assert np.array_equal(a.dataset_mask(), b.dataset_mask())
    assert all(sha(p) == digest for p,digest in before.items())
    assert not out.with_name(out.name+'.work').exists()


def fast_fixture(tmp_path):
    source, cfg = fixture(tmp_path)
    fast = tmp_path/'fast'
    fast.mkdir()
    with rasterio.open(source) as src:
        valid = src.dataset_mask() > 0
        values = np.zeros((src.height,src.width),'uint8')
        values[:,16:45] = 1
        values[:,45:] = 2
        values[~valid] = 0
        profile = src.profile.copy()
        profile.update(count=1,nodata=None)
        with rasterio.open(fast/'classes.tif','w',**profile) as dst:
            dst.write(values,1)
            dst.write_mask(valid.astype('uint8')*255)
            dst.update_tags(class_names=json.dumps({0:'unresolved',1:'grass',2:'tree'}))
        # Detection support deliberately disagrees with the resolved class raster.
        write_layer(fast/'classification.gpkg','observed_features',[
            dict(object_id=47,class_id=1,score=.9,observations=2,geometry=box(*src.bounds))],
            {'object_id':'int64','class_id':'int32','score':'float64','observations':'int32'},src.crs.to_wkt())
    (fast/'complete.json').write_text('{}')
    return source,cfg,fast,values


def test_fast_classes_and_source_ids_feed_standard_outputs(tmp_path, monkeypatch):
    source,cfg,fast,values = fast_fixture(tmp_path)
    monkeypatch.setattr('automage.pipeline._classify_diagnostics', fail_inference)
    out = tmp_path/'result'
    result = generate_objects(source,out,classification=fast,dictionary=cfg.dictionary,config=cfg)
    with rasterio.open(out/'objects.tif') as ds:
        ids = ds.read(1)
        transform = ds.transform
    with sqlite3.connect(out/'classification.gpkg') as db:
        assert db.execute('SELECT feature_id FROM features').fetchall() == [(47,)]
        rows = db.execute('SELECT object_id,class_auto,purity,pixel_count FROM objects ORDER BY object_id').fetchall()
        assert {r[1] for r in rows} == {'grass','tree','unclassified'}
        names = ['unclassified','grass','tree']
        for oid,name,purity,pixels in rows:
            counts = np.bincount(values[ids==oid],minlength=3)
            assert name == names[counts.argmax()]
            assert purity == pytest.approx(counts.max()/counts.sum())
            assert pixels == counts.sum()
        assert db.execute('PRAGMA foreign_key_check').fetchall() == []
        assert db.execute('SELECT DISTINCT feature_id FROM object_features').fetchall() == [(47,)]
    geometry = read_layer(out/'classification.gpkg','objects')
    restored = rasterize([(g,r[0]) for g,r in zip(geometry,rows)],out_shape=ids.shape,transform=transform,dtype='uint32')
    assert np.array_equal(restored,ids)
    assert sum(g.area for g in geometry) == pytest.approx(unary_union(geometry).area)
    assert result['classification_input_kind'] == 'fast'
    assert result['objects']['timings']['slic_seconds'] > 0


def test_parcel_boundary_plot_and_whole_image_mode(tmp_path):
    source,cfg,fast,_ = fast_fixture(tmp_path)
    boundary = tmp_path/'parcel.gpkg'
    with rasterio.open(source) as src:
        p = src.transform
        geometry = box(*(p*(10,50)),*(p*(60,10)))
        write_layer(boundary,'parcels',[{'PARUNIQ':29142,'geometry':geometry}],{'PARUNIQ':'int64'},src.crs.to_wkt())
        expected = (src.dataset_mask()>0) & geometry_mask([geometry],out_shape=src.shape,transform=src.transform,invert=True)
    out = tmp_path/'parcel_output'
    result = generate_objects(source,out,classification=fast,dictionary=cfg.dictionary,
                              config=dataclasses.replace(cfg,object_block=0),boundary=boundary,
                              boundary_layer='parcels',plot_id=29142,region_m=2.4)
    with rasterio.open(out/'objects.tif') as raster:
        assert np.array_equal(raster.read(1)>0,expected)
    with sqlite3.connect(out/'classification.gpkg') as db:
        assert db.execute('SELECT DISTINCT plot_id FROM objects').fetchall() == [(29142,)]
        assert db.execute('SELECT COUNT(*) FROM objects WHERE reviewed!=0 OR class_auto!=class_final').fetchone()[0] == 0
    assert result['configuration']['object_region_px'] == 12
    assert result['objects']['block_px'] == 0
    assert result['objects']['plots'] == 1


def test_imagery_only_and_cli(tmp_path, monkeypatch):
    source,cfg = fixture(tmp_path)
    monkeypatch.setattr('automage.pipeline._classify_diagnostics', fail_inference)
    out = tmp_path/'result'
    result = main(['objects','--input',str(source),'--out',str(out),
                   '--dictionary',cfg.dictionary,'--object-region-px','12','--wall-seconds','60'])
    assert result['state']=='complete'
    with sqlite3.connect(out/'classification.gpkg') as db:
        assert db.execute('SELECT COUNT(*) FROM features').fetchone()[0]==0
        assert db.execute('SELECT COUNT(*) FROM object_features').fetchone()[0]==0
        assert db.execute("SELECT COUNT(*) FROM objects WHERE class_auto!='unclassified'").fetchone()[0]==0
    with pytest.raises(FileExistsError):
        generate_objects(source,out)


def test_local_staging_preserves_output_contract_and_cleans_up(tmp_path):
    source,cfg,fast,_ = fast_fixture(tmp_path)
    out = tmp_path/'server_result'
    local = tmp_path/'scratch'
    result = generate_objects(source,out,classification=fast,dictionary=cfg.dictionary,config=cfg,local_work=local)
    assert list(local.iterdir()) == []
    assert result['source'] == str(source)
    assert result['classification_input'] == str(fast)
    assert {p.name for p in out.iterdir()} == {'classification.gpkg','features','objects.tif','overview.png','summary.json'}
    for name,digest in result['output_sha256'].items():
        assert sha(out/name)==digest


def test_reject_misaligned_grid_and_wrong_dictionary(tmp_path):
    source,cfg,fast,_ = fast_fixture(tmp_path)
    with pytest.raises(ValueError,match='dictionary.*required'):
        generate_objects(source,tmp_path/'missing_dictionary',classification=fast)
    wrong = tmp_path/'wrong.json'
    definition = json.loads(Path(cfg.dictionary).read_text())
    definition['classes'][0]['name'] = 'wrong'
    wrong.write_text(json.dumps(definition))
    with pytest.raises(ValueError,match='Dictionary'):
        generate_objects(source,tmp_path/'wrong_labels',classification=fast,dictionary=wrong)
    with rasterio.open(fast/'classes.tif','r+') as raster:
        raster.transform = raster.transform * rasterio.Affine.translation(.5,0)
    with pytest.raises(ValueError,match='aligned'):
        generate_objects(source,tmp_path/'misaligned',classification=fast,dictionary=cfg.dictionary)
    assert not (tmp_path/'wrong_labels').exists()
    assert not (tmp_path/'misaligned').exists()


def test_fully_valid_blocks_skip_expensive_mask_centroids(tmp_path, monkeypatch):
    source,cfg = fixture(tmp_path)
    with rasterio.open(source,'r+') as src:
        values = src.read()
        values[values==0] = 120
        src.write(values)
    def forbidden(*args, **kwargs):
        raise AssertionError('Full valid blocks do not need masked seed clustering')
    monkeypatch.setattr('skimage.segmentation.slic_superpixels._get_mask_centroids',forbidden)
    out = tmp_path/'whole_image'
    result = generate_objects(source,out,config=dataclasses.replace(cfg,object_block=0,device='cpu',model=''))
    with rasterio.open(out/'objects.tif') as src:
        assert (src.read(1)>0).all()
    assert result['objects']['count']>0


def test_boundary_cannot_silently_drop_the_rest_of_a_parcel(tmp_path):
    source,cfg = fixture(tmp_path)
    boundary = tmp_path/'larger_parcel.gpkg'
    with rasterio.open(source) as src:
        geometry = box(*src.bounds).buffer(1)
        write_layer(boundary,'parcels',[{'geometry':geometry}],{},src.crs.to_wkt())
    out = tmp_path/'partial'
    with pytest.raises(ValueError,match='fully cover'):
        generate_objects(source,out,config=cfg,boundary=boundary,boundary_layer='parcels')
    assert not out.exists()
