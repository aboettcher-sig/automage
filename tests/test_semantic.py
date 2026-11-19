"""Probability preservation, grid/identity correctness, and staged publication."""
import dataclasses
import json
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from automage.config import Config, sha
from automage import pipeline, staging
from automage.raster import plan


class SemanticModel:
    metadata={'test':'synthetic continuous semantic probabilities'}
    repairs=[]
    def __init__(self):self.calls=0
    def infer_semantic(self,rgb,entries,deadline):
        self.calls+=1
        ramp=np.broadcast_to(np.linspace(.00001,.02,1008,dtype='float32'),(1008,1008))
        for entry in entries:
            yield entry,ramp*self.calls if entry['band']==1 else .02-ramp/2


def fixture(tmp_path,width=2050):
    source=tmp_path/'source.tif'
    with rasterio.open(source,'w',driver='GTiff',width=width,height=50,count=3,dtype='uint8',
                       crs='EPSG:3857',transform=from_origin(100,200,.5,.5),nodata=0) as dst:
        a=np.full((3,50,width),100,'uint8');a[:,:6]=0;dst.write(a)
    weights=tmp_path/'weights';weights.mkdir();(weights/'model.safetensors').write_bytes(b'stub')
    dictionary=tmp_path/'dictionary.json'
    dictionary.write_text(json.dumps({'classes':[dict(id='p0193',name='test class',source_prompt_id=193,
        types=[dict(id='p0193',name='two independent prompts',prompts=['park','neighborhood'])])]}))
    cfg=Config(model=str(weights),dictionary=str(dictionary),output_mode='semantic',
        threshold=0,target_gsd=1,wall_seconds=600,output_bytes=16*1024*1024)
    return source,cfg


def test_zero_threshold_and_unchanged_default():
    assert Config(threshold=0).validate().threshold==0
    assert Config().output_mode=='features'
    with pytest.raises(ValueError):Config(threshold=-.1).validate()


def test_continuous_scores_identity_grid_overlap_and_resume(tmp_path):
    source,cfg=fixture(tmp_path)
    out=tmp_path/'out';model=SemanticModel()
    info=plan(source,cfg)
    assert len(info['windows'])==2
    result=pipeline.classify(source,out,cfg,model=model)
    assert result['state']=='complete' and model.calls==2
    assert result['semantic_cutoff']==0 and not result['semantic_probabilities_thresholded']
    assert result['coverage']['unexecuted_valid_pixels']==0
    with rasterio.open(out/'semantic_probabilities.tif') as src:
        assert src.count==2 and src.dtypes==('float32','float32')
        assert src.descriptions==('park','neighborhood')
        assert [src.width,src.height]==info['analysis_size']
        assert src.transform.a==pytest.approx(.5*info['factor'])
        assert src.tags(1)['concept_id']=='p0193' and src.tags(1)['source_prompt_id']=='193'
        a=src.read()
        assert np.isnan(a[:,:2]).all()
        values=a[0][np.isfinite(a[0])]
        assert values.min()<.0001 and values.max()<.05
        assert np.unique(values).size>100
        # The second overlapping window is reduced by max, without a cutoff.
        x=info['windows'][1][0]+200
        expected=max(np.linspace(.00001,.02,1008,dtype='float32')[x],
                     2*np.linspace(.00001,.02,1008,dtype='float32')[200])
        assert a[0,10,x]==pytest.approx(expected)
    with rasterio.open(out/'semantic_labels.tif') as src:
        ids=src.read(1);valid=np.isfinite(a).all(0)
        np.testing.assert_array_equal(ids[valid],a.argmax(0)[valid]+1)
        assert (ids[~valid]==65535).all()
    with rasterio.open(out/'semantic_probability.tif') as src:
        np.testing.assert_allclose(src.read(1)[valid],a.max(0)[valid])
    prompts=json.loads((out/'prompts.json').read_text())
    assert [p['band'] for p in prompts]==[1,2]
    assert [p['prompt'] for p in prompts]==['park','neighborhood']
    assert pipeline.classify(source,out,dataclasses.replace(cfg,resume=True),model=model)['state']=='complete'
    assert model.calls==2
    with pytest.raises(ValueError,match='identity'):
        pipeline.classify(source,out,dataclasses.replace(cfg,resume=True,target_gsd=2),model=model)


def test_semantic_staging_verifies_and_cleans(tmp_path):
    source,cfg=fixture(tmp_path,width=50)
    out=tmp_path/'server/output';local=tmp_path/'local'
    result=staging.classify_staged(source,out,local,cfg,model=SemanticModel())
    assert result['state']=='complete'
    receipt=staging.read(out/'staging.json')
    assert receipt['state']=='complete'
    for name,digest in receipt['files'].items():
        assert sha(staging.remote_file(out,name))==digest
    assert (out/'semantic_probabilities.tif').is_file()
    assert (out/'semantic_labels.tif').is_file()
    assert not list((local/'inputs').rglob('*.tif'))
    assert not list((local/'results').rglob('*.tif'))
