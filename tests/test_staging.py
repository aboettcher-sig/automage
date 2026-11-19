"""Transfer integrity, bounded pipeline and recovery without real model inference."""
import dataclasses
import json
from pathlib import Path
import shutil

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from automage.config import Config, sha
from automage import pipeline, staging


class FakeModel:
    metadata = {'test': 'synthetic masks; no GPU or semantic validation'}
    repairs = []
    def __init__(self):
        self.calls = 0
    def infer(self, rgb, entries, deadline):
        self.calls += 1
        mask = np.zeros((1, 1008, 1008), bool)
        mask[0, 8:16, 8:16] = True
        yield entries[0], mask, np.array([.8])


def setup(tmp_path):
    source = tmp_path / 'server/inputs'
    source.mkdir(parents=True)
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=False):
        with rasterio.open(source / 'C001.tif', 'w', driver='GTiff', width=40, height=40,
                           count=3, dtype='uint8', crs='EPSG:3857', transform=from_origin(100,200,1,1)) as f:
            f.write(np.full((3,40,40),100,'uint8'))
            mask = np.full((40,40),255,'uint8');mask[:4] = 0;f.write_mask(mask)
    weights = tmp_path / 'weights';weights.mkdir()
    (weights / 'model.safetensors').write_bytes(b'unit test weights, not a model')
    cfg = Config(model=str(weights), objects=True, wall_seconds=600, output_bytes=16*1024*1024)
    return source, tmp_path/'server/results', tmp_path/'local', cfg


def test_pipeline_roundtrip_names_sidecars_cleanup_and_resume(tmp_path):
    source, output, local, cfg = setup(tmp_path)
    shutil.copyfile(source/'C001.tif', source/'C002.tif')
    shutil.copyfile(source/'C001.tif.msk', source/'C002.tif.msk')
    original = {p.name:sha(p) for p in source.iterdir()}
    model = FakeModel()
    result = staging.classify_staged(source, output, local, cfg, model=model)
    assert result['state'] == 'complete' and model.calls == 2
    for name in ['C001','C002']:
        receipt = staging.read(output/name/'staging.json')
        assert receipt['state'] == 'complete'
        assert len(receipt['sources']) == 2
        assert (output/name/'classification.gpkg').is_file()
        assert (output/(name+'.work')/'concept_scores.tif').is_file()
        assert not (local/'inputs'/name).exists()
        assert not (local/'results'/name).exists()
        for key,value in receipt['files'].items():
            assert sha(staging.remote_file(output/name,key)) == value
    assert {p.name:sha(p) for p in source.iterdir()} == original
    # A fresh local cache can skip already-published scenes after a reboot.
    again = staging.classify_staged(source,output,tmp_path/'new-local',dataclasses.replace(cfg,resume=True),model=model)
    assert again == result and model.calls == 2
    with pytest.raises(ValueError,match='different'):
        staging.classify_staged(source,output,local,dataclasses.replace(cfg,resume=True,prompt_batch=16),model=model)
    (output/'C001'/'overview.png').write_bytes(b'changed')
    with pytest.raises(ValueError,match='output changed'):
        staging.classify_staged(source,output,local,dataclasses.replace(cfg,resume=True),model=model)


@pytest.fixture
def ready_job(tmp_path):
    source, output, local, cfg = setup(tmp_path)
    cfg = dataclasses.replace(cfg, objects=False)
    input_dir = local/'inputs/C001';input_dir.mkdir(parents=True)
    for p in source.iterdir():shutil.copyfile(p,input_dir/p.name)
    out = local/'results/C001'
    pipeline.classify(input_dir/'C001.tif',out,cfg,model=FakeModel())
    sources = [dict(server=str(p),local=str(input_dir/p.name),sha256=sha(p),
                    size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in sorted(source.iterdir())]
    return dict(name='C001',server_out=str(output/'C001'),local_out=str(out),
                input_dir=str(input_dir),server_source=str(source/'C001.tif'),
                source_files=[r['server'] for r in sources],sources=sources,
                request={'dictionary_sha256':sha(cfg.dictionary),'test':'transfer'},
                configuration=cfg.asdict())


def test_failed_upload_reuses_complete_local_result(ready_job,monkeypatch):
    job = ready_job
    original = staging.copy_verified
    calls = []
    def fail(source,target,expected=None):
        calls.append(str(target))
        if len(calls)==3:raise OSError('simulated connection loss')
        return original(source,target,expected)
    monkeypatch.setattr(staging,'copy_verified',fail)
    with pytest.raises(OSError,match='connection loss'):staging.upload(job)
    assert Path(job['local_out']).exists()
    assert not Path(job['server_out']).exists()
    monkeypatch.setattr(staging,'copy_verified',original)
    staging.upload(job)
    assert staging.completed(job)
    assert not Path(job['local_out']).exists()


def test_interruption_between_work_and_scene_renames(ready_job,monkeypatch):
    job = ready_job
    rename = Path.rename
    def fail(path,target):
        if path.name=='_publishing_C001':raise OSError('simulated rename interruption')
        return rename(path,target)
    monkeypatch.setattr(Path,'rename',fail)
    with pytest.raises(OSError,match='rename interruption'):staging.upload(job)
    assert Path(job['server_out']+'.work').exists()
    assert not Path(job['server_out']).exists()
    assert Path(job['local_out']).exists()
    monkeypatch.setattr(Path,'rename',rename)
    staging.upload(job)
    assert staging.completed(job)


def test_changed_source_keeps_local_result(ready_job):
    job=ready_job
    with Path(job['server_source']).open('ab') as f:f.write(b'changed')
    with pytest.raises(ValueError,match='input changed'):staging.upload(job)
    assert Path(job['local_out']).exists()
    assert not Path(job['server_out']).exists()


def test_corrupt_transfer_never_replaces_destination(tmp_path,monkeypatch):
    source,target=tmp_path/'source',tmp_path/'target'
    source.write_bytes(b'new');target.write_bytes(b'existing')
    original=staging.sha
    monkeypatch.setattr(staging,'sha',lambda p:'bad' if str(p).endswith('.part') else original(p))
    with pytest.raises(ValueError,match='checksum differs'):staging.copy_verified(source,target)
    assert target.read_bytes()==b'existing'
    monkeypatch.setattr(staging,'sha',original)
    staging.copy_verified(source,target)
    assert target.read_bytes()==b'new'


def test_insufficient_space_stops_before_inference(tmp_path,monkeypatch):
    source,output,local,cfg=setup(tmp_path)
    model=FakeModel()
    usage=shutil.disk_usage(tmp_path)
    monkeypatch.setattr(shutil,'disk_usage',lambda p:type(usage)(usage.total,usage.used,0))
    with pytest.raises(OSError,match='GiB free'):
        staging.classify_staged(source,output,local,cfg,model=model)
    assert model.calls==0 and not output.exists()
