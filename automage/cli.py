"""One configuration/API for command line and notebook."""
import argparse,json
from pathlib import Path
from .config import Config,load_dictionary,concepts
from .raster import plan

def main(argv=None):
    parser=argparse.ArgumentParser(prog="automage", description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    for command in ['classify','plan']:
        p=sub.add_parser(command);p.add_argument('--input',required=True);p.add_argument('--out',required=command=='classify');p.add_argument('--model',default=Config.model,help='Optional model directory override; defaults to bundled SAM3');p.add_argument('--dictionary',default=Config.dictionary)
        p.add_argument('--scale',type=float,default=1);p.add_argument('--target-gsd',type=float);p.add_argument('--overlap',type=float,default=.2);p.add_argument('--prompt-batch',type=int,default=8);p.add_argument('--max-windows',type=int);p.add_argument('--wall-seconds',type=int,default=5400);p.add_argument('--objects',action='store_true');p.add_argument('--resume',action='store_true')
        p.add_argument('--object-region-px',type=int,default=28,help='Target superpixel width in source pixels')
        p.add_argument('--object-compactness',type=float,default=12.)
        p.add_argument('--object-block',type=int,default=2048,help='SLIC block width; 0 processes the whole image')
        p.add_argument('--object-purity',type=float,default=.8)
        p.add_argument('--autocast-dtype',choices=['float16','bfloat16'],default=None)
        p.add_argument('--output-mode',choices=['features','semantic'],default='features')
        p.add_argument('--semantic-dtype',choices=['float32','uint8'],default='float32',help='Semantic probability storage; uint8 uses round(p*254), with 255 nodata')
        p.add_argument('--no-semantic-work-copy',action='store_true',help='Keep semantic rasters only in the output directory, with verification references in .work')
        p.add_argument('--threshold',type=float,default=.5,help='Instance detection cutoff; semantic probabilities are always unthresholded')
        if command=='classify':p.add_argument('--local-work',help='Local staging directory; stream inputs from --input and verified outputs back to --out')
    from .fast.options import add_arguments
    add_arguments(sub.add_parser('classify-fast', help='Coarse-to-fine cover and object classification'))
    from .object_command import add_arguments as object_arguments
    object_arguments(sub.add_parser('objects', help='Standard SLIC objects from imagery and optional saved classification; no inference'))
    a=parser.parse_args(argv)
    if a.command=='classify-fast':
        from .fast import run_cli
        return run_cli(a)
    if a.command=='objects':
        from .object_command import run_cli
        return run_cli(a)
    cfg=Config(model=a.model,dictionary=a.dictionary,scale=a.scale,target_gsd=a.target_gsd,overlap=a.overlap,prompt_batch=a.prompt_batch,max_windows=a.max_windows,wall_seconds=a.wall_seconds,objects=a.objects,resume=a.resume,object_region_px=a.object_region_px,object_compactness=a.object_compactness,autocast_dtype=a.autocast_dtype)
    cfg.output_mode=a.output_mode;cfg.threshold=a.threshold
    cfg.object_block=a.object_block;cfg.object_purity=a.object_purity
    cfg.semantic_dtype=a.semantic_dtype;cfg.semantic_work_copy=not a.no_semantic_work_copy
    if a.command=='plan':
        info=plan(a.input,cfg);types=concepts(load_dictionary(cfg.dictionary));info.update(concepts=len(types),prompt_entries=sum(len(t['prompts']) for t in types),configuration=cfg.asdict());print(json.dumps(info,indent=2));return info
    if a.local_work:
        from .staging import classify_staged
        result=classify_staged(a.input,a.out,a.local_work,cfg)
        print(json.dumps(result,indent=2));return result
    from .pipeline import classify
    source=Path(a.input)
    if source.is_dir():
        paths=sorted(p for p in source.rglob('*') if p.suffix.lower() in ('.tif','.tiff'))
        if not paths:raise ValueError('No source GeoTIFFs')
        if Path(a.out).resolve().is_relative_to(source.resolve()):raise ValueError('Output root must not be inside input discovery root')
        result={str(p.relative_to(source)):classify(p,Path(a.out)/p.relative_to(source).with_suffix(''),cfg) for p in paths}
    else:result=classify(a.input,a.out,cfg)
    print(json.dumps(result,indent=2));return result


def entrypoint():
    """Console entry point; command results are printed by main."""
    main()
