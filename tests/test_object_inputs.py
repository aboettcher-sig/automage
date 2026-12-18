import json
import sqlite3
import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from automage.config import Config
from automage.features import write_layer
from automage.object_command import generate_objects


def test_multiple_saved_tiles_cover_one_review_unit_without_inference(tmp_path,monkeypatch):
    image=tmp_path/'image.tif'
    transform=from_origin(500000,4430000,1,1)
    with rasterio.open(image,'w',driver='GTiff',width=80,height=40,count=3,dtype='uint8',
                       crs='EPSG:32613',transform=transform) as dst:dst.write(np.full((3,40,80),120,'uint8'))
    dictionary=tmp_path/'dictionary.json'
    dictionary.write_text(json.dumps({'classes':[
        {'name':'grass','types':[{'id':'g','name':'grass','prompts':['grass']}]},
        {'name':'roof','types':[{'id':'r','name':'roof','prompts':['roof']}]}]}))
    manifest=[]
    for i in range(2):
        product=tmp_path/f'tile_{i}';product.mkdir()
        tf=transform*rasterio.Affine.translation(i*40,0)
        with rasterio.open(product/'classes.tif','w',driver='GTiff',width=40,height=40,count=1,
                           dtype='uint8',crs='EPSG:32613',transform=tf) as dst:
            values=np.full((40,40),i+1,'uint8');values[:3]=0
            dst.write(values,1);dst.write_colormap(1,{0:(0,0,0,255),1:(0,255,0,255),2:(255,0,0,255)})
            dst.update_tags(class_names=json.dumps({0:'unresolved',1:'grass',2:'roof'}))
            geometry=box(*dst.bounds)
        write_layer(product/'classification.gpkg','observed_features',
            [dict(object_id=5,class_id=i+1,score=.9,observations=1,geometry=geometry)],
            {'object_id':'int64','class_id':'int32','score':'float64','observations':'int32'},'EPSG:32613')
        (product/'complete.json').write_text('{}')
        manifest.append({'id':f'tile_{i}','product':str(product)})
    path=tmp_path/'inputs.json';path.write_text(json.dumps(manifest))
    def forbid(*a,**kw):raise AssertionError('Inference must not run')
    monkeypatch.setattr('automage.pipeline._classify_diagnostics',forbid)
    out=tmp_path/'result'
    result=generate_objects(image,out,classification_manifest=path,dictionary=dictionary,
                            config=Config(object_region_px=10,object_block=0),plot_id=123)
    assert result['inference']['performed'] is False
    with rasterio.open(out/'classes.tif') as ds:
        values=ds.read(1)
        assert (values[3:,:40]==1).all() and (values[3:,40:]==2).all()
        assert (values[:3]==0).all() and (ds.dataset_mask()>0).all()
    with rasterio.open(out/'objects.tif') as ds:assert (ds.read(1)>0).all()
    with sqlite3.connect(out/'classification.gpkg') as db:
        assert db.execute('SELECT feature_id FROM features ORDER BY feature_id').fetchall()==[(5,),((1<<32)+5,)]
        assert db.execute('SELECT DISTINCT plot_id FROM objects').fetchall()==[(123,)]
        assert db.execute('PRAGMA foreign_key_check').fetchall()==[]
    assert (out/'source_features.csv').is_file()
