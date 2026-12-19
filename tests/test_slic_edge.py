from pathlib import Path
import json
import numpy as np
import rasterio
from rasterio.transform import from_origin
from automage.config import Config
from automage.object_command import generate_objects


def test_one_segment_masked_edge_retains_every_valid_pixel(tmp_path):
    image=tmp_path/'image.tif'
    valid=np.zeros((80,80),bool)
    valid[1:9,1:9]=True
    valid[51:53,51:53]=True
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True),rasterio.open(image,'w',driver='GTiff',
        width=80,height=80,count=3,dtype='uint8',crs='EPSG:32613',
        transform=from_origin(500000,4430000,1,1)) as ds:
        ds.write(np.full((3,80,80),120,'uint8'));ds.write_mask(valid.astype('uint8')*255)
    result=generate_objects(image,tmp_path/'out',config=Config(object_region_px=28,object_block=2048))
    assert result['objects']['pixel_count']==68
    assert result['objects']['count']==2
    assert result['inference']['performed'] is False
    with rasterio.open(tmp_path/'out/objects.tif') as ds:
        labels=ds.read(1)
        assert np.array_equal(labels>0,valid)
        assert labels[1,1]!=labels[51,51]


def test_masked_slic_partial_small_island_is_retained_as_one_object(tmp_path,monkeypatch):
    image=tmp_path/'image.tif'
    valid=np.zeros((80,80),bool)
    valid[1:41,1:41]=True
    valid[70:72,70:72]=True
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True),rasterio.open(image,'w',driver='GTiff',
        width=80,height=80,count=3,dtype='uint8',crs='EPSG:32613',
        transform=from_origin(500000,4430000,1,1)) as ds:
        ds.write(np.full((3,80,80),120,'uint8'));ds.write_mask(valid.astype('uint8')*255)

    def partial_island(rgb,**kwargs):
        assert kwargs['n_segments']==2
        labels=np.zeros(valid.shape,'int32')
        labels[1:41,1:41]=1
        labels[70,70]=1
        return labels

    monkeypatch.setattr('automage.objects.slic',partial_island)
    result=generate_objects(image,tmp_path/'out',config=Config(object_region_px=28,object_block=2048))
    assert result['objects']['pixel_count']==1604
    assert result['objects']['count']==2
    with rasterio.open(tmp_path/'out/objects.tif') as ds:
        labels=ds.read(1)
        assert np.array_equal(labels>0,valid)
        assert np.unique(labels[1:41,1:41]).tolist()==[1]
        assert np.unique(labels[70:72,70:72]).tolist()==[2]
