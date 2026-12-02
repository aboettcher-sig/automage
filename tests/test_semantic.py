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


class QuantizationModel:
    metadata={'test':'quantization endpoints, ties, zeros and overlapping ramps'}
    repairs=[]
    def __init__(self):self.calls=0
    def infer_semantic(self,rgb,entries,deadline):
        self.calls+=1
        ramp=np.linspace(0,1,1008,dtype='float32')
        for entry in entries:
            values=ramp*(1 if self.calls==1 else .75) if entry['band']==1 else .1+.6*ramp
            values=values.copy()
            values[:5]=[0,.0001,.2,.2,1] if entry['band']==1 else [0,.0002,.2001,.205,1]
            yield entry,np.broadcast_to(values,(1008,1008))


def test_semantic_dtype_validation_and_cli(tmp_path,capsys):
    from automage.cli import main
    assert Config().semantic_dtype=='float32'
    assert Config(semantic_dtype='uint8').validate().semantic_dtype=='uint8'
    with pytest.raises(ValueError,match='semantic_dtype'):
        Config(semantic_dtype='uint16').validate()
    source,cfg=fixture(tmp_path,width=50)
    result=main(['plan','--input',str(source),'--dictionary',cfg.dictionary,
                 '--output-mode','semantic','--semantic-dtype','uint8','--no-semantic-work-copy'])
    assert result['configuration']['semantic_dtype']=='uint8'
    assert result['configuration']['semantic_work_copy'] is False
    assert json.loads(capsys.readouterr().out)['configuration']==json.loads(json.dumps(result['configuration']))


@pytest.mark.parametrize('width',[50,2050])
def test_uint8_encoding_error_overlap_and_labels(tmp_path,width):
    source,cfg=fixture(tmp_path,width=width)
    floating=tmp_path/'float';encoded=tmp_path/'uint8'
    pipeline.classify(source,floating,cfg,model=QuantizationModel())
    result=pipeline.classify(source,encoded,dataclasses.replace(cfg,semantic_dtype='uint8'),model=QuantizationModel())
    assert result['semantic_dtype']=='uint8' and result['semantic_quantized']
    assert result['semantic_scale']==1/254 and result['semantic_offset']==0
    assert result['semantic_nodata']==255
    assert 'all prompts rounded to 0' in result['label_meaning']
    for name in ['semantic_probabilities.tif','semantic_probability.tif']:
        with rasterio.open(floating/name) as ref,rasterio.open(encoded/name) as src:
            expected=ref.read();a=src.read();valid=np.isfinite(expected)
            assert src.dtypes==('uint8',)*src.count and src.nodata==255
            assert src.scales==pytest.approx((1/254,)*src.count)
            assert src.offsets==(0,)*src.count and src.tags()['quantized']=='true'
            np.testing.assert_array_equal(a[~valid],255)
            np.testing.assert_array_equal(src.read_masks()>0,valid)
            np.testing.assert_array_equal(a[valid],np.rint(expected[valid].astype('float64')*254))
            assert np.max(np.abs(a[valid].astype('float64')/254-expected[valid]))<=1/508+1e-15
            if src.count==2:probabilities=a
    with rasterio.open(floating/'semantic_labels.tif') as ref,rasterio.open(encoded/'semantic_labels.tif') as src:
        labels=src.read(1);float_labels=ref.read(1)
        assert src.dtypes==('uint16',) and src.nodata==65535
        valid=(probabilities!=255).all(0)
        high=probabilities.max(0)
        ties=(probabilities==high).sum(0)>1
        comparable=valid & ~ties & (high>0)
        np.testing.assert_array_equal(labels[comparable],float_labels[comparable])
        np.testing.assert_array_equal(labels[valid & (high>0)],probabilities.argmax(0)[valid & (high>0)]+1)
        assert (labels[valid & (high==0)]==0).all()
        assert (labels[~valid]==65535).all()
        if width==50:
            assert float_labels[10,1]==2 and labels[10,1]==0
            assert float_labels[10,2]==2 and labels[10,2]==1
            assert labels[10,3]==2 and probabilities[0,10,4]==254
    if width==2050:
        # Check both directions of the overlap maximum against window-local values.
        info=plan(source,cfg);offset=info['windows'][1][0]
        for local_x in [4,200,800]:
            x=offset+local_x
            ramp=np.linspace(0,1,1008,dtype='float32')
            later=1.0 if local_x==4 else ramp[local_x]*np.float32(.75)
            expected=max(ramp[x],later)
            assert probabilities[0,10,x]==np.rint(float(expected)*254)


def test_uint8_unexecuted_pixels_remain_nodata(tmp_path):
    source,cfg=fixture(tmp_path)
    cfg=dataclasses.replace(cfg,semantic_dtype='uint8',max_windows=1)
    out=tmp_path/'partial'
    result=pipeline.classify(source,out,cfg,model=QuantizationModel())
    assert result['state']=='incomplete_window_limit'
    for name,nodata in [('semantic_probabilities.tif',255),('semantic_probability.tif',255),('semantic_labels.tif',65535)]:
        with rasterio.open(out/name) as src:
            a=src.read()
            assert (a[:,:,1008:]==nodata).all()
            assert (a[:,:2]==nodata).all()


@pytest.mark.parametrize('dtype',['float32','uint8'])
@pytest.mark.parametrize('work_copy',[False,True])
def test_semantic_resume_verifies_storage_and_single_copy(tmp_path,dtype,work_copy):
    source,cfg=fixture(tmp_path,width=50)
    cfg=dataclasses.replace(cfg,semantic_dtype=dtype,semantic_work_copy=work_copy)
    out=tmp_path/'result';model=QuantizationModel()
    first=pipeline.classify(source,out,cfg,model=model)
    for name in ['semantic_probabilities.tif','semantic_probability.tif','semantic_labels.tif']:
        assert (out/name).is_file()
        assert (tmp_path/'result.work'/name).exists()==work_copy
    again=pipeline.classify(source,out,dataclasses.replace(cfg,resume=True),model=model)
    assert json.loads(json.dumps(first))==again and model.calls==1
    for change in [dict(semantic_dtype='uint8' if dtype=='float32' else 'float32'),dict(semantic_work_copy=not work_copy)]:
        with pytest.raises(ValueError,match='identity'):
            pipeline.classify(source,out,dataclasses.replace(cfg,resume=True,**change),model=model)
    with (out/'semantic_probabilities.tif').open('ab') as f:f.write(b'corruption')
    with pytest.raises(ValueError,match='Output changed'):
        pipeline.classify(source,out,dataclasses.replace(cfg,resume=True),model=model)


@pytest.mark.parametrize('work_copy',[False,True])
def test_uint8_staging_publication_and_fresh_cache_resume(tmp_path,work_copy):
    source,cfg=fixture(tmp_path,width=50)
    cfg=dataclasses.replace(cfg,semantic_dtype='uint8',semantic_work_copy=work_copy)
    out=tmp_path/'server/output';local=tmp_path/'local';model=QuantizationModel()
    first=staging.classify_staged(source,out,local,cfg,model=model)
    assert first['state']=='complete' and model.calls==1
    receipt=staging.read(out/'staging.json')
    for key,digest in receipt['files'].items():
        assert sha(staging.remote_file(out,key))==digest
    for name in ['semantic_probabilities.tif','semantic_probability.tif','semantic_labels.tif']:
        assert ('work/'+name in receipt['files'])==work_copy
        assert (out.with_name('output.work')/name).exists()==work_copy
    with rasterio.open(out/'semantic_probabilities.tif') as src:
        assert src.dtypes==('uint8','uint8') and src.nodata==255
        assert src.scales==pytest.approx((1/254,1/254))
    assert not list((local/'results').rglob('*.tif'))
    again=staging.classify_staged(source,out,tmp_path/'fresh-cache',dataclasses.replace(cfg,resume=True),model=model)
    assert again==first and model.calls==1
    with (out/'semantic_probability.tif').open('ab') as f:f.write(b'corruption')
    with pytest.raises(ValueError,match='output changed'):
        staging.classify_staged(source,out,tmp_path/'corrupt-cache',dataclasses.replace(cfg,resume=True),model=model)


def test_uint8_single_copy_interrupted_publication(tmp_path,monkeypatch):
    from pathlib import Path
    source,cfg=fixture(tmp_path,width=50)
    cfg=dataclasses.replace(cfg,semantic_dtype='uint8',semantic_work_copy=False)
    out=tmp_path/'local/result';remote=tmp_path/'server/result';model=QuantizationModel()
    pipeline.classify(source,out,cfg,model=model)
    stat=source.stat()
    job=dict(name='result',local_out=str(out),server_out=str(remote),input_dir=str(tmp_path/'local/inputs'),
             server_source=str(source),source_files=[str(source)],sources=[dict(server=str(source),
             sha256=sha(source),size=stat.st_size,mtime_ns=stat.st_mtime_ns)],
             request={'dictionary_sha256':sha(cfg.dictionary)})
    original=staging.copy_verified
    def fail(src,dst,expected=None):
        if Path(dst).name=='semantic_probability.tif':raise OSError('interrupted upload')
        return original(src,dst,expected)
    monkeypatch.setattr(staging,'copy_verified',fail)
    with pytest.raises(OSError,match='interrupted upload'):staging.upload(job)
    assert out.exists() and not remote.exists()
    assert not (out.with_name('result.work')/'semantic_probabilities.tif').exists()
    monkeypatch.setattr(staging,'copy_verified',original)
    staging.upload(job)
    assert staging.completed(job) and not out.exists() and model.calls==1


def test_uint8_overlap_ignores_nodata_from_either_window(tmp_path,monkeypatch):
    from automage import semantic
    source,cfg=fixture(tmp_path)
    cfg=dataclasses.replace(cfg,semantic_dtype='uint8')
    windows=plan(source,cfg)['windows'];offset=windows[1][0]
    original=semantic.read_window
    def masked_window(src,window,info,settings,stretch):
        rgb,valid,native=original(src,window,info,settings,stretch)
        valid[10,200 if window[0]==0 else 100]=False
        return rgb,valid,native
    monkeypatch.setattr(semantic,'read_window',masked_window)
    out=tmp_path/'out'
    pipeline.classify(source,out,cfg,model=QuantizationModel())
    ramp=np.linspace(0,1,1008,dtype='float32')
    with rasterio.open(out/'semantic_probabilities.tif') as src:
        a=src.read(1)
        # Later nodata must not replace a previously valid value.
        assert a[10,offset+100]==np.rint(float(ramp[offset+100])*254)
        # Earlier nodata must not win over a later valid value.
        assert a[10,200]==np.rint(float(ramp[200-offset]*np.float32(.75))*254)
