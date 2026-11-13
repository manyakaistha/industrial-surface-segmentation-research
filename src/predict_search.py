"""Cache flip predictions, calibrate foreground-heavy score estimates, write candidates.

No training and no public submissions. Both estimated competition scores are explicitly
proxies because the official evaluation page omits complete scorer implementation.
"""
import sys
from pathlib import Path
if __package__ in (None, ''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse
import csv
import json
import time
import shutil
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import torch
from tqdm.auto import tqdm
from src.config import Config, CLASSES, HEIGHT, WIDTH
from src.data.dataset import load_records, read_rows, SurfaceDataset
from src.data.rle import rle_encode
from src.models.segmentation import probabilities
from src.metrics.segmentation import (postprocess, component_areas, image_scores,
    summarize_scores, competition_score_estimates, evaluate_probabilities,
    search_area_variant_scores, calibrate_competition_estimate)
from src.predict import load_predictors, read_checkpoint_calibration, validate_submission
from src.training.loop import make_loader
from src.utils.seed import seed_everything
from src.utils.logging import RunLogger, run_metadata, sha256_file

@torch.inference_mode()
def cache_flip_predictions(model, dataset, cfg, device, directory, modes, fingerprint):
    """Native geometry; inverse h/v flips before averaging; share forward passes."""
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    manifest=directory/'manifest.json'
    signature=dict(fingerprint=fingerprint,modes=list(modes),
        image_ids=[r['image_id'] for r in dataset.records],head=cfg.head,
        clahe=cfg.clahe,std_floor=cfg.std_floor,device=str(device),amp=cfg.amp,
        batch_size=cfg.batch_size,deterministic=cfg.deterministic,allow_tf32=cfg.allow_tf32)
    paths={mode:directory/f'{mode}.npy' for mode in modes}
    target_path=directory/'targets.npy'
    if manifest.exists() and json.loads(manifest.read_text())==signature:
        if all(p.exists() for p in paths.values()) and (dataset.test or target_path.exists()):
            print(f'Reusing verified prediction cache: {directory}',flush=True)
            return {k:np.load(v,mmap_mode='r') for k,v in paths.items()},None if dataset.test else np.load(target_path,mmap_mode='r')
    required=len(dataset)*4*HEIGHT*WIDTH*(4*len(modes)+(0 if dataset.test else 1))
    reclaim=sum(p.stat().st_size for p in list(paths.values())+[target_path] if p.exists())
    if shutil.disk_usage(directory).free+reclaim < required+512*1024**2:
        raise OSError('Insufficient cache disk space: need prediction arrays plus 512 MiB headroom')
    # Invalidate completion BEFORE overwriting arrays; interrupted writes cannot reuse it.
    manifest.unlink(missing_ok=True)
    arrays={k:np.lib.format.open_memmap(p,mode='w+',dtype=np.float32,
        shape=(len(dataset),4,HEIGHT,WIDTH)) for k,p in paths.items()}
    targets=None if dataset.test else np.lib.format.open_memmap(target_path,mode='w+',dtype=np.uint8,shape=(len(dataset),4,HEIGHT,WIDTH))
    index=0
    views=flip_views(modes)
    for batch in tqdm(make_loader(dataset,cfg),desc=f'Caching {directory.name}: {len(views)} flip views',unit='batch',dynamic_ncols=True,mininterval=1.0):
        x=batch['image'].to(device,non_blocking=device.type=='cuda')
        sums=None
        for view_id,dims in enumerate(views):
            with torch.autocast(device_type=device.type,enabled=cfg.amp and device.type=='cuda'):
                p=probabilities(model(x.flip(dims) if dims else x).float(),cfg.head)
                if dims:p=p.flip(dims)
            sums=p if sums is None else sums+p
            mode={0:'none',1:'hflip',3:'hvflip'}.get(view_id)
            if mode in arrays:
                arrays[mode][index:index+len(x)]=(sums/(view_id+1)).cpu().numpy()
        if targets is not None:targets[index:index+len(x)]=batch['mask'].numpy().astype(np.uint8)
        index+=len(x)
    for a in arrays.values():a.flush()
    if targets is not None:targets.flush()
    manifest.write_text(json.dumps(signature,indent=2))
    return arrays,targets

def write_cached_submission(probs, image_ids, cfg, settings, output):
    template_path=Path(cfg.data_root)/'sample_submission.csv'
    template=read_rows(template_path)
    encoded={}
    for image_id,p in tqdm(zip(image_ids,probs),total=len(image_ids),desc='Encoding candidate CSV',unit='image',dynamic_ncols=True):
        masks=postprocess(p,settings['thresholds'],settings['min_area'],cfg.head)
        for c,cls in enumerate(CLASSES):encoded[(image_id,cls)]=rle_encode(masks[c]) or ' '
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=['ID','image_id','defect_type','mask_rle'])
        writer.writeheader()
        writer.writerows(dict(r,mask_rle=encoded[(r['image_id'],r['defect_type'])]) for r in template)
    validation=validate_submission(output,template_path)
    output.with_suffix('.metadata.json').write_text(json.dumps(dict(settings=settings,validation=validation),indent=2))
    return output

def flip_views(modes):
    if not modes or len(set(modes))!=len(modes) or not set(modes).issubset({'none','hflip','hvflip'}):
        raise ValueError('invalid or duplicate flip modes')
    return [(),(-1,),(-2,),(-2,-1)] if 'hvflip' in modes else ([(),(-1,)] if 'hflip' in modes else [()])


def cleanup_prediction_caches(checkpoint, output_dir):
    """Remove only named disposable arrays/manifests, preserving models/OOF/logs."""
    checkpoint=Path(checkpoint);out=Path(output_dir)
    paths=[checkpoint.parent/'cache'/name for name in ('probs.npy','targets.npy')]
    for stage in ('validation','test'):
        paths.extend(out/'cache'/stage/name for name in ('none.npy','hflip.npy','hvflip.npy','targets.npy','manifest.json'))
    allowed={str(p.resolve()) for p in paths}
    # Jupyter may retain failed frames with open memmaps; unlink alone won't free them.
    tb=getattr(sys,'last_traceback',None)
    while tb is not None:
        for value in list(tb.tb_frame.f_locals.values()):
            values=list(value.values()) if isinstance(value,dict) else [value]
            for a in values:
                if isinstance(a,np.memmap) and str(Path(a.filename).resolve()) in allowed:
                    a._mmap.close()
        tb=tb.tb_next
    reclaimed=0
    for path in paths:
        if path.exists() and not path.is_symlink():
            reclaimed+=path.stat().st_size
            path.unlink()
            print(f'Removed disposable cache: {path}',flush=True)
    print(f'Reclaimed {reclaimed/1024**3:.2f} GiB; free disk={shutil.disk_usage(out).free/1024**3:.2f} GiB',flush=True)
    return reclaimed


@torch.inference_mode()
def stream_flip_submissions(model, dataset, cfg, device, results, output_dir):
    """Share flip forwards; immediately encode masks, never save test probability maps."""
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    modes=tuple(results);views=flip_views(modes)
    encoded={mode:{} for mode in modes}
    for batch in tqdm(make_loader(dataset,cfg),desc=f'Test inference + RLE: {len(views)} views (no disk cache)',unit='batch',dynamic_ncols=True,mininterval=1):
        x=batch['image'].to(device,non_blocking=device.type=='cuda')
        sums=None
        for view_id,dims in enumerate(views):
            with torch.autocast(device_type=device.type,enabled=cfg.amp and device.type=='cuda'):
                p=probabilities(model(x.flip(dims) if dims else x).float(),cfg.head)
                if dims:p=p.flip(dims)
            sums=p if sums is None else sums+p
            mode={0:'none',1:'hflip',3:'hvflip'}.get(view_id)
            if mode not in results:continue
            settings=results[mode]
            for image_id,pr in zip(batch['image_id'],(sums/(view_id+1)).cpu().numpy()):
                masks=postprocess(pr,settings['thresholds'],settings['min_area'],cfg.head)
                for c,cls in enumerate(CLASSES):encoded[mode][(image_id,cls)]=rle_encode(masks[c]) or ' '
    template_path=Path(cfg.data_root)/'sample_submission.csv'
    template=read_rows(template_path);submissions={}
    for mode in modes:
        path=out/f'submission_{mode}_weighted.csv';temporary=path.with_suffix('.csv.tmp')
        with temporary.open('w',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=['ID','image_id','defect_type','mask_rle'])
            writer.writeheader()
            writer.writerows(dict(r,mask_rle=encoded[mode][(r['image_id'],r['defect_type'])]) for r in template)
        validation=validate_submission(temporary,template_path)
        temporary.replace(path)
        path.with_suffix('.metadata.json').write_text(json.dumps(dict(settings=results[mode],validation=validation),indent=2))
        submissions[mode]=str(path)
    return submissions


def read_completed_inference_calibrations(checkpoint, output_dir, modes):
    """Verify completed settings before permitting cache cleanup or inference recovery."""
    flip_views(modes)
    fingerprint=sha256_file(checkpoint)
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    results={}
    for mode in modes:
        path=Path(output_dir)/f'{mode}_calibration.json'
        settings=json.loads(path.read_text())
        if (settings.get('checkpoint_sha256')!=fingerprint or settings.get('fold')!=saved['fold'] or settings.get('tta_mode')!=mode):
            raise ValueError(f'Calibration is not bound to this checkpoint/fold/mode: {path}')
        thresholds=settings['thresholds'];areas=settings['min_area']
        if len(thresholds)!=4 or len(areas)!=4 or not all(np.isfinite(t) and 0<=t<=1 for t in thresholds) or not all(np.isfinite(a) and a>=0 and int(a)==a for a in areas):
            raise ValueError(f'Invalid calibration settings: {path}')
        if not np.isfinite(settings['metrics']['score_pair_proxy']):raise ValueError('Invalid calibration score')
        results[mode]=settings
    return results


def resume_comprehensive_inference(checkpoint, cfg, output_dir, modes=('none','hvflip')):
    """Recovery from disk exhaustion: reuse completed calibration; rerun test only."""
    start=time.perf_counter();out=Path(output_dir)
    results=read_completed_inference_calibrations(checkpoint,out,modes)
    if not (Path(cfg.data_root)/'sample_submission.csv').exists():raise FileNotFoundError('Set CONFIG data_root to the mounted competition')
    cleanup_prediction_caches(checkpoint,out)
    seed_everything(cfg.seed,cfg.deterministic)
    models,effective,device=load_predictors([checkpoint],cfg)
    records=load_records(effective)
    metadata=run_metadata(effective,records,device)
    metadata.update(checkpoint_sha256=sha256_file(checkpoint),inference_modes=list(modes),resumed_test_only=True,score_is_estimate=True)
    logger=RunLogger(effective,metadata,'inference-recovery',out,job_type='inference')
    try:
        ids=sorted({r['image_id'] for r in read_rows(Path(effective.data_root)/'sample_submission.csv')})
        dataset=SurfaceDataset([dict(image_id=i) for i in ids],effective,test=True)
        submissions=stream_flip_submissions(models[0],dataset,effective,device,results,out)
        ranking=sorted(results,key=lambda k:results[k]['metrics']['score_pair_proxy'],reverse=True)
        summary=dict(ranking=ranking,recommended_submission=submissions[ranking[0]],submissions=submissions,
            results={k:{n:v for n,v in r.items() if n!='trials'} for k,r in results.items()},
            resumed_test_only=True,wall_seconds=time.perf_counter()-start,score_is_estimate=True,selection_biased=True)
        for mode,path in submissions.items():
            logger.log({f'inference/{mode}/{k}':v for k,v in results[mode]['metrics'].items()})
            logger.run.save(str(Path(path).resolve()),base_path=str(out.resolve()),policy='now')
        (out/'summary.json').write_text(json.dumps(summary,indent=2))
        logger.finish(summary)
        return summary
    except BaseException:
        logger.run.finish(exit_code=1)
        raise


def comprehensive_inference(checkpoint, cfg, output_dir, modes=('none','hflip','hvflip'), threshold_grid=None, area_grid=None, rounds=1):
    """Use only the checkpoint's canonical held-out fold; emit three calibrated candidates."""
    start=time.perf_counter();out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    if not set(modes).issubset({'none','hflip','hvflip'}) or not modes:raise ValueError('invalid flip modes')
    threshold_grid=threshold_grid or [round(0.1+0.05*i,2) for i in range(17)]
    area_grid=area_grid or [0,10,50,100,200,500,1000]
    seed_everything(cfg.seed,cfg.deterministic)
    models,effective,device=load_predictors([checkpoint],cfg)
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    fold=saved['fold'];initial=read_checkpoint_calibration(checkpoint)
    records=load_records(effective)
    val_records=[r for r in records if r['fold']==fold]
    fingerprint=sha256_file(checkpoint)
    metadata=run_metadata(effective,records,device)
    metadata.update(checkpoint_sha256=fingerprint,source_encoder=saved['config']['encoder'],inference_modes=list(modes),search_threshold_grid=threshold_grid,search_area_grid=area_grid,score_is_estimate=True)
    logger=RunLogger(effective,metadata,'inference',out,job_type='inference')
    try:
        # Completed fold outputs are durable; probability caches can be recreated.
        cleanup_prediction_caches(checkpoint,out)
        results={}
        for mode in modes:
            print(f'Calibrating {mode} against foreground-heavy estimated competition score...',flush=True)
            val_probs,targets=cache_flip_predictions(models[0],SurfaceDataset(val_records,effective),effective,device,out/'cache'/'validation',(mode,),fingerprint)
            current_probs=val_probs[mode]
            try:
                settings=calibrate_competition_estimate(current_probs,targets,effective,initial,threshold_grid,area_grid,rounds)
            finally:
                current_probs._mmap.close()
                targets._mmap.close()
            settings.update(tta_mode=mode,checkpoint_sha256=fingerprint,fold=fold)
            results[mode]=settings
            calibration_path=out/f'{mode}_calibration.json'
            temporary=calibration_path.with_suffix('.json.tmp')
            temporary.write_text(json.dumps(settings,indent=2));temporary.replace(calibration_path)
            cleanup_prediction_caches(checkpoint,out)
            logger.log({f'inference/{mode}/{k}':v for k,v in settings['metrics'].items()})
            print(f"{mode}: estimated score={settings['metrics']['score_pair_proxy']:.5f}, foreground Dice={settings['metrics']['foreground_dice']:.5f}",flush=True)
        ranking=sorted(results,key=lambda k:results[k]['metrics']['score_pair_proxy'],reverse=True)
        ids=sorted({r['image_id'] for r in read_rows(Path(effective.data_root)/'sample_submission.csv')})
        dataset=SurfaceDataset([dict(image_id=i) for i in ids],effective,test=True)
        submissions=stream_flip_submissions(models[0],dataset,effective,device,results,out)
        for mode in modes:
            path=Path(submissions[mode])
            try:
                logger.artifact(path,f'current-run-{mode}-weighted-submission','submission')
            except (ValueError,RuntimeError) as error:
                # Optional CSV uploads must not discard a finished inference experiment.
                print(f'W&B artifact upload failed; preserving CSV and using run files: {error}',flush=True)
                logger.log({f'inference/{mode}/artifact_upload_error':str(error)})
                logger.run.save(str(path.resolve()),base_path=str(out.resolve()),policy='now')
        summary=dict(ranking=ranking,recommended_submission=submissions[ranking[0]],submissions=submissions,
            results={k:{n:v for n,v in s.items() if n!='trials'} for k,s in results.items()},
            wall_seconds=time.perf_counter()-start,
            score_is_estimate=True,selection_biased=True)
        (out/'summary.json').write_text(json.dumps(summary,indent=2))
        logger.finish(summary)
        print(json.dumps(summary,indent=2),flush=True)
        return summary
    except BaseException:
        logger.run.finish(exit_code=1)
        raise

def predict_search_main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',required=True)
    parser.add_argument('--output-dir',default='runs/comprehensive_inference')
    parser.add_argument('--data-root',default='data/public')
    parser.add_argument('--batch-size',type=int,default=8)
    parser.add_argument('--device',default='auto')
    parser.add_argument('--rounds',type=int,default=1)
    args=parser.parse_args()
    cfg=Config(data_root=args.data_root,batch_size=args.batch_size,device=args.device,
        wandb_entity='',wandb_project='')
    comprehensive_inference(args.checkpoint,cfg,args.output_dir,rounds=args.rounds)

if __name__=='__main__':predict_search_main()
