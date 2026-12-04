"""Packaged coarse-to-fine application with isolated per-run caches."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from .options import parser


def run_cli(args):
    # Keep mutable evidence caches and model patches inside a fresh worker.
    # This also permits consecutive API calls without retaining the prior run.
    command = [sys.executable, '-m', 'automage.fast']
    paths = {'image': '--input', 'images': '--manifest', 'output': '--local-work',
             'publish': '--out', 'model': '--model', 'fine_dictionary': '--fine-dictionary',
             'context_dictionary': '--context-dictionary', 'policy': '--policy', 'prepared_inputs': '--prepared-inputs'}
    for name, flag in paths.items():
        value = getattr(args, name)
        if value is not None:
            command.extend([flag, str(Path(value).resolve())])
    for name in ('scene_id', 'io_workers', 'cache_gib', 'cpu_threads', 'object_workers', 'archive_workers'):
        value = getattr(args, name)
        if value is not None:
            command.extend(['--' + name.replace('_', '-'), str(value)])
    for name in ('sequential', 'keep_local'):
        if getattr(args, name):
            command.append('--' + name.replace('_', '-'))
    env = os.environ.copy()
    package_parent = str(Path(__file__).resolve().parents[2])
    env['PYTHONPATH'] = package_parent + os.pathsep + env.get('PYTHONPATH', '')
    subprocess.run(command, check=True, cwd=tempfile.gettempdir(), env=env)
    return json.loads((Path(args.output) / 'application_complete.json').read_text())


def classify_fast(source=None, *, out, local_work, manifest=None, **options):
    """Classify one registered tile or a manifest; return the delivered run summary.

    Keyword options use the CLI names with underscores, e.g. keep_local=True.
    The worker prints progress directly and raises on failure. Both destinations
    must be empty; successful publication is verified before scratch is removed.
    """
    if (source is None) == (manifest is None):
        raise ValueError('Provide either source or manifest')
    argv = ['--input' if source is not None else '--manifest', str(source or manifest),
            '--out', str(out), '--local-work', str(local_work)]
    for key, value in options.items():
        if value is None or value is False:
            continue
        argv.append('--' + key.replace('_', '-'))
        if value is not True:
            argv.append(str(value))
    return run_cli(parser().parse_args(argv))
