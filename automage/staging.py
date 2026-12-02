"""Bounded server/local/server transfer around the native classification pipeline."""
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import dataclasses
import fcntl
import hashlib
import json
import multiprocessing
from pathlib import Path
import shutil
import time

import rasterio

from .config import Config, ROOT, model_sha, sha
from . import pipeline


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.part')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def event(scene, phase):
    print(json.dumps({'scene': scene, 'phase': phase}), flush=True)


def copy_verified(source, target, expected=None):
    """Stream once, verify the destination, then expose the complete file."""
    source, target = Path(source), Path(target)
    if expected is not None and target.is_file() and sha(target) == expected:
        return expected
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + '.part')
    before = source.stat()
    digest = hashlib.sha256()
    with source.open('rb') as src, temporary.open('wb') as dst:
        for block in iter(lambda: src.read(4 * 1024 * 1024), b''):
            digest.update(block)
            dst.write(block)
    after = source.stat()
    value = digest.hexdigest()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('Source changed during transfer: ' + str(source))
    if expected is not None and value != expected:
        raise ValueError('Source checksum differs: ' + str(source))
    if sha(temporary) != value:
        raise ValueError('Transfer checksum differs: ' + str(target))
    temporary.replace(target)
    return value


def stage(job):
    event(job['name'], 'downloading')
    saved = Path(job['job_file'])
    previous = read(saved) if saved.exists() else None
    if previous and previous['request'] != job['request']:
        raise ValueError('Local job belongs to a different run')
    if previous and {r['server'] for r in previous['sources']} != set(job['source_files']):
        raise ValueError('Local job belongs to different source files')
    files = []
    for source in job['source_files']:
        target = Path(job['input_dir']) / Path(source).name
        expected = None
        if previous:
            expected = next(r['sha256'] for r in previous['sources'] if r['server'] == source)
            if sha(source) != expected:
                raise ValueError('Server input changed: ' + source)
        value = copy_verified(source, target, expected)
        info = Path(source).stat()
        files.append({'server': source, 'local': str(target), 'sha256': value,
                      'size': info.st_size, 'mtime_ns': info.st_mtime_ns})
    job = {**job, 'sources': files}
    write(saved, job)
    event(job['name'], 'input_ready')
    return job


def remote_file(root, key):
    section, relative = key.split('/', 1)
    path = Path(relative)
    if path.is_absolute() or '..' in path.parts or section not in ('output', 'work'):
        raise ValueError('Invalid transfer record path')
    base = root if section == 'output' else root.with_name(root.name + '.work')
    return base / path


def completed(job):
    out = Path(job['server_out'])
    if not out.exists():
        return False
    record = read(out / 'staging.json')
    if record['request'] != job['request'] or record['state'] != 'complete':
        raise ValueError('Existing server output belongs to a different run: ' + str(out))
    if {r['server'] for r in record['sources']} != set(job['source_files']):
        raise ValueError('Existing output belongs to different source files')
    for source in record['sources']:
        if sha(source['server']) != source['sha256']:
            raise ValueError('Server input changed: ' + source['server'])
    for key, expected in record['files'].items():
        if sha(remote_file(out, key)) != expected:
            raise ValueError('Completed server output changed: ' + key)
    return True


def upload(job):
    """Publish both native directories; preserve local copies on any failure."""
    out, remote = Path(job['local_out']), Path(job['server_out'])
    work = out.with_name(out.name + '.work')
    summary, raw = read(out / 'summary.json'), read(work / 'summary.json')
    if summary['state'] != 'complete' or raw['state'] != 'complete':
        raise ValueError('Incomplete classification cannot be published')
    if raw['processed_windows'] != raw['planned_windows'] or raw['coverage']['unexecuted_valid_pixels']:
        raise ValueError('Classification has unexecuted windows/pixels')
    identity = read(work / 'provenance.json')['identity']
    for source in job['sources']:
        current = Path(source['server']).stat()
        if (current.st_size, current.st_mtime_ns) != (source['size'], source['mtime_ns']):
            raise ValueError('Server input changed after staging; local evidence retained')
    source_hash = next(r['sha256'] for r in job['sources'] if r['server'] == job['server_source'])
    if identity['source_sha256'] != source_hash or identity['dictionary_sha256'] != job['request']['dictionary_sha256']:
        raise ValueError('Classification source/dictionary differs from staged input')
    if raw.get('published_output_sha256'):
        from .semantic import verify_published_outputs
        verify_published_outputs(work,raw,summary['output_sha256'])
    files = {}
    for prefix, directory, manifest in [('output', out, summary), ('work', work, raw)]:
        hashes = {**manifest['output_sha256'], 'summary.json': sha(directory / 'summary.json')}
        actual = {str(p.relative_to(directory)) for p in directory.rglob('*') if p.is_file()}
        if actual != set(hashes):
            raise ValueError('Unexpected or missing local output files: ' + str(directory))
        files.update({prefix + '/' + key: value for key, value in hashes.items()})
    record = {'state': 'uploading', 'request': job['request'], 'sources': job['sources'], 'files': files}
    hidden = remote.with_name('_publishing_' + remote.name)
    hidden_work = hidden.with_name(hidden.name + '.work')
    owner = hidden / 'staging.json'
    if remote.exists():
        if completed(job):
            cleanup(job)
            return str(remote)
    if hidden.exists():
        if not owner.is_file() or read(owner) != record:
            # A finished receipt can remain hidden if interrupted before rename.
            previous = read(owner) if owner.is_file() else {}
            if {**previous, 'state': 'uploading'} != record:
                raise ValueError('Unrelated partial server output: ' + str(hidden))
    elif hidden_work.exists() or remote.with_name(remote.name + '.work').exists():
        raise FileExistsError('Existing working output without an owned upload receipt')
    write(owner, record)
    event(job['name'], 'uploading')
    for key, expected in files.items():
        section, relative = key.split('/', 1)
        local = (out if section == 'output' else work) / relative
        target = remote_file(hidden, key)
        promoted_work = remote.with_name(remote.name + '.work')
        if section == 'work' and promoted_work.exists():
            if sha(promoted_work / relative) != expected:
                raise ValueError('Previously promoted working output changed')
            continue
        copy_verified(local, target, expected)
    # The public scene directory appears last, after both complete file sets pass.
    promoted_work = remote.with_name(remote.name + '.work')
    if not promoted_work.exists():
        hidden_work.rename(promoted_work)
    write(owner, {**record, 'state': 'complete'})
    hidden.rename(remote)
    cleanup(job)
    event(job['name'], 'complete')
    return str(remote)


def cleanup(job):
    """Only owned per-scene files, and only after a verified server publication."""
    out = Path(job['local_out'])
    for p in (out, out.with_name(out.name + '.work'), Path(job['input_dir'])):
        if p.exists():
            shutil.rmtree(p)


def publish(job):
    """CPU process: reuse native raw inference, export locally, then upload."""
    out = Path(job['local_out'])
    if not (out / 'summary.json').exists() or read(out / 'summary.json')['state'] != 'complete':
        rawdir = Path(job['raw_out'])
        raw = read(rawdir / 'summary.json')
        if raw['state'] != 'complete':
            raise ValueError('Raw inference is incomplete; local evidence retained')
        cfg = Config(**job['configuration'])
        original = pipeline._classify_diagnostics
        def cached(source, work, config, concept_ids, model, deadline):
            if Path(source) != Path(job['local_source']) or concept_ids is not None or model is not None:
                raise ValueError('Unexpected native publication request')
            rawdir.rename(work)
            return raw
        event(job['name'], 'exporting_locally')
        try:
            pipeline._classify_diagnostics = cached
            pipeline.classify(job['local_source'], out, cfg,
                              deadline=time.monotonic() + max(0, cfg.wall_seconds - raw['seconds']))
        finally:
            pipeline._classify_diagnostics = original
    return upload(job)


def classify_staged(source, output, local_work, config=None, *, model=None):
    """One GPU worker, one CPU publisher, one input ahead; all imagery I/O local."""
    cfg = (config or Config()).validate()
    source, output, local = map(lambda p: Path(p).resolve(), (source, output, local_work))
    if source.is_dir() and output.is_relative_to(source):
        raise ValueError('Output root must not be inside input discovery root')
    for server in (source, output):
        if local.is_relative_to(server) or server.is_relative_to(local):
            raise ValueError('Local work must be separate from server inputs and outputs')
    paths = sorted(p for p in source.rglob('*') if p.is_file() and p.suffix.lower() in ('.tif', '.tiff')) if source.is_dir() else [source]
    if not paths:
        raise ValueError('No source GeoTIFFs')
    settings = dataclasses.replace(cfg, resume=False).asdict()
    request = json.loads(json.dumps(dict(source=str(source), output=str(output), settings=settings,
        dictionary_sha256=sha(cfg.dictionary), model_sha256=model_sha(cfg.model),
        code_sha256={name: sha(ROOT / name) for name in ['config.py','raster.py','model.py','pipeline.py','features.py','objects.py','deliverables.py','staging.py','semantic.py']})))
    local.mkdir(parents=True, exist_ok=True)
    with (local / '.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = local / 'run.json'
        if manifest.exists():
            if read(manifest) != request:
                raise ValueError('Local work directory belongs to different inputs/settings/output')
            if not cfg.resume:
                raise FileExistsError('Local run exists; use --resume')
        elif any(p.name != '.lock' for p in local.iterdir()):
            raise FileExistsError('Choose an empty local work directory')
        write(manifest, request)
        copy_verified(cfg.dictionary, local / 'dictionary.json', request['dictionary_sha256'])
        local_cfg = dataclasses.replace(cfg, dictionary=str(local / 'dictionary.json'), resume=False)
        jobs = []
        destinations = set()
        for path in paths:
            relative = path.relative_to(source) if source.is_dir() else Path(path.name)
            stem = relative.with_suffix('')
            remote = output / stem if source.is_dir() else output
            if remote in destinations:
                raise ValueError('Input names map to the same output: ' + str(remote))
            destinations.add(remote)
            with rasterio.open(path) as raster:
                sources = set([str(path)] + raster.files)
            # Preserve common sidecars even when GDAL directory discovery is off.
            sources.update(str(p) for suffix in ('.msk','.ovr','.aux.xml')
                           if (p := Path(str(path) + suffix)).is_file())
            sources = sorted(sources)
            if any(Path(p).parent != path.parent for p in sources):
                raise ValueError('Input dependencies must be alongside the GeoTIFF')
            input_dir = local / 'inputs' / stem
            result = local / 'results' / stem
            job = dict(name=str(stem), request=request, source_files=sources,
                server_source=str(path), server_out=str(remote), input_dir=str(input_dir),
                local_source=str(input_dir / path.name), local_out=str(result),
                raw_out=str(result.with_name(result.name + '.raw')),
                job_file=str(local / 'jobs' / stem.parent / (stem.name + '.json')),
                configuration=local_cfg.asdict())
            if remote.exists():
                if not cfg.resume:
                    raise FileExistsError('Server output exists; use --resume: ' + str(remote))
                completed(job)
                cleanup(job)
                event(str(stem), 'already_complete')
            else:
                jobs.append(job)
        if not jobs:
            return {'state': 'complete', 'outputs': [str(p) for p in sorted(destinations)]}
        # At most two output sets and three input scenes (publisher/current/next).
        input_sizes = sorted((sum(Path(p).stat().st_size for p in j['source_files']) for j in jobs), reverse=True)
        needs_export = sum(not ((Path(j['local_out']) / 'summary.json').is_file() and
                               read(Path(j['local_out']) / 'summary.json')['state'] == 'complete') for j in jobs)
        cached_bytes = sum(p.stat().st_size for p in local.rglob('*') if p.is_file())
        required = max(0, min(2, needs_export) * cfg.output_bytes + sum(input_sizes[:3]) - cached_bytes)
        if shutil.disk_usage(local).free < required:
            raise OSError(f'Local work needs {required / 2**30:.1f} GiB free for the bounded queue')
        gpu = model
        own_gpu = model is None
        pending = None
        try:
            with ThreadPoolExecutor(max_workers=1) as downloads, ProcessPoolExecutor(
                    max_workers=1, mp_context=multiprocessing.get_context('spawn')) as publisher:
                ready = downloads.submit(stage, jobs[0])
                for index in range(len(jobs)):
                    if pending is not None and pending.done():
                        pending.result()
                    job = ready.result()
                    if index + 1 < len(jobs):
                        ready = downloads.submit(stage, jobs[index + 1])
                    raw_summary = Path(job['raw_out']) / 'summary.json'
                    final_summary = Path(job['local_out']) / 'summary.json'
                    reusable = any(p.is_file() and read(p)['state'] == 'complete' for p in (raw_summary, final_summary))
                    if not reusable:
                        if gpu is None:
                            from .model import Sam3
                            gpu = Sam3(local_cfg)
                        event(job['name'], 'classifying_locally')
                        Path(job['raw_out']).parent.mkdir(parents=True, exist_ok=True)
                        raw = pipeline._classify_diagnostics(job['local_source'], job['raw_out'], local_cfg, model=gpu)
                        if raw['state'] != 'complete':
                            raise ValueError('Incomplete inference; local evidence retained')
                    if pending is not None:
                        pending.result()  # Backpressure: never accumulate an export queue.
                    pending = publisher.submit(publish, job)
                pending.result()
        finally:
            if own_gpu and gpu is not None:
                gpu.close()
    return {'state': 'complete', 'outputs': [str(p) for p in sorted(destinations)]}
