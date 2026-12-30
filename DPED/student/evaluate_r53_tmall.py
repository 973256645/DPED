"""Tmall R5.3 full-ranking evaluation, no training. Use trusted RecBole checkpoints.
Pass --rce-checkpoint and --dped-checkpoint with --check-only to find the
teacher seed. Add --mbht-checkpoint and remove --check-only for full ranking.
The teacher uses a separate process with MBHT's own RecBole implementation.
"""
import sys
import subprocess
import re
import tempfile
import argparse
import csv
import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parent
NAMES = dict(rce_kd="Mamba4RecBehaviorP3State2RCEKDSharedTeacher",
             dped="Mamba4RecBehaviorP3State2RCEDPEDSharedTeacherEfficient")

def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def dump(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf8')


def table(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def groups(counts, size):
    # Nearest-rank 80th percentile of positive training-target counts.
    # Keep all boundary ties together. Zero-frequency targets are separate.
    ordered = sorted(counts.values())
    require(ordered and min(ordered)>0 and min(counts)>0 and max(counts)<size, 'Invalid training targets')
    cutoff = ordered[math.ceil(.8*len(ordered))-1]
    g = {i: ('unseen' if not counts[i] else 'tail' if counts[i]<=cutoff else 'head')
         for i in range(1, size)}
    require('head' in g.values(), 'Degenerate popularity split')
    return g, cutoff


def rank(items, y):
    return items.index(y)+1 if y in items else 0


def metrics(ids, predictions, targets, g):
    rs = [rank(predictions[i], targets[i]) for i in ids]
    tail = {x for x in g if g[x]=='tail'}
    freq = Counter(x for i in ids for x in predictions[i] if x in tail)
    n = len(ids)
    return dict(n=n, hits=sum(bool(r) for r in rs),
                hr10=sum(bool(r) for r in rs)/n if n else None,
                ndcg10=sum(1/math.log2(1+r) for r in rs if r)/n if n else None,
                mrr10=sum(1/r for r in rs if r)/n if n else None,
                distinct_tail_recommended=len(freq), tail_catalog_size=len(tail),
                tail_coverage10=len(freq)/len(tail) if n else None,
                tail_slot_share10=sum(freq.values())/(10*n) if n else None)


def analyse(out, targets, g, preds, teacher_mode, meta):
    ids = list(range(len(targets)))
    require(all(y in g for y in targets), 'Invalid target ID')
    for name, lists in preds.items():
        require(len(lists)==len(ids) and all(len(row)==len(set(row))==10 and all(x in g for x in row)
                                            for row in lists), 'Invalid top-10: '+name)
    accuracy, errors = [], []
    ranks = {k:[rank(row,y) for row,y in zip(v,targets)] for k,v in preds.items()}
    for group in ['all','head','tail','unseen']:
        ix = [i for i in ids if group=='all' or g[targets[i]]==group]
        for name, lists in preds.items():
            subset = ix
            accuracy.append(dict(method=name, protocol='full',
                                 target_group=group, **metrics(subset,lists,targets,g)))
        if teacher_mode:
            for state in ['miss','hit']:
                sub = [i for i in ix if bool(ranks['teacher'][i])==(state=='hit')]
                for method in ['rce_kd','dped']:
                    n = len(sub)
                    wrong = [len((set(preds['teacher'][i]) & set(preds[method][i]))-{targets[i]}) for i in sub]
                    same = sum(preds[method][i][0]==preds['teacher'][i][0] for i in sub)
                    hits = sum(ranks[method][i]>0 for i in sub)
                    errors.append(dict(protocol=teacher_mode,target_group=group,teacher_top10=state,
                        student=method,n=n,student_hits=hits,student_misses=n-hits,
                        student_hit_rate=hits/n if n else None,student_miss_rate=(n-hits)/n if n else None,
                        same_top1_rate=same/n if n else None,
                        mean_shared_nontarget_top10=sum(wrong)/n if n else None))
    table(out/'accuracy_coverage.csv', accuracy)
    if errors:
        table(out/'teacher_errors.csv',errors)
    table(out/'per_instance.csv', [dict(test_index=i,session_internal_id=meta['sessions'][i],
         target_internal_id=y,target_group=g[y],target_in_history=meta['repeat'][i],
         **{k+'_rank10':v[i] for k,v in ranks.items()},
         **{k+'_top10':' '.join(map(str,v[i])) for k,v in preds.items()}) for i,y in enumerate(targets)])
    info={k:v for k,v in meta.items() if k not in ('sessions','repeat')}
    info.update(teacher_protocol=teacher_mode or 'unavailable',test_rows=len(ids),
        repeat_targets=sum(meta['repeat']),catalog_groups=dict(Counter(g.values())),
        accuracy=accuracy,teacher_errors=errors,
        definitions=['Popularity = count as training target only. Tail = positive counts <= empirical 80th percentile; head = above; unseen = zero training targets.',
        'Use all rows for catalogue tail coverage: distinct tail items recommended / tail catalogue size. Slot share is a separate metric.',
        'Full ranking excludes only padding for all three models. Repeated targets are retained.',
        'Rank 0 means outside top 10. On teacher misses, student hit rate measures recovery. Shared misses and non-target overlap are descriptive, not causal.',
        'One checkpoint pair. No multi-seed uncertainty estimate.'])
    dump(out/'summary.json',info)
    for row in accuracy:
        if row['target_group']=='all':
            print(row)
    print('Output:',out)


def load(path):
    # RecBole checkpoints include pickled Config objects.
    import torch
    if not path.is_file():
        raise FileNotFoundError(path)
    import inspect
    kwargs={'weights_only':False} if 'weights_only' in inspect.signature(torch.load).parameters else {}
    return torch.load(str(path),map_location='cpu',**kwargs)


def get(c,key,default=None):
    v=c.final_config_dict if hasattr(c,'final_config_dict') else c
    return v.get(key,default)


def mapping(dataset):
    return hashlib.sha256(chr(10).join(map(str,dataset.field2id_token['item_id'])).encode()).hexdigest()


def records(test):
    f=test.inter_feat
    s=f['session_id'].cpu().long().tolist()
    y=f['item_id'].cpu().long().tolist()
    x=f['item_id_list'].cpu().long()
    lengths=(x!=0).sum(1).tolist()
    require(len(s)==5008 and len(set(s))==len(s), 'Expected 5,008 unique Tmall test sessions')
    require(all(lengths),'Empty history')
    require(all(all(row[:n]) and not any(row[n:]) for row,n in zip(x.tolist(),lengths)), 'Expected right padding')
    return s,y,x,lengths


def top(scores):
    import torch
    scores[:,0]=-float('inf')
    val,idx=torch.topk(scores,10,dim=1)
    require(torch.isfinite(val).all().item(),'Invalid top-10 scores')
    return idx.cpu().tolist()


def history_hash(x):
    return hashlib.sha256(','.join(str(v) for v in x if v).encode()).hexdigest()


def paths_for_data(d):
    files=[d/('mbht_taobao.'+phase+'.inter') for phase in ('train','valid','test')]
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
    return files


def teacher_parts(ck,expected):
    import torch
    require(isinstance(ck,dict),'Expected a dictionary in the MBHT checkpoint')
    fmt=next((key for key in ('state_dict','model_state_dict') if key in ck),None)
    weights=ck[fmt] if fmt else ck
    require(isinstance(weights,dict) and weights and all(
        isinstance(k,str) and torch.is_tensor(v) for k,v in weights.items()),
        f'Expected MBHT model weights, not an export/cache. Top-level keys: {list(ck)[:12]}')
    if all(k.startswith('module.') for k in weights):
        weights={k[7:]:v for k,v in weights.items()}
    c=ck.get('config')
    if c is None:
        c=ck.get('config_dict')
    sources=[]
    for name,obj in [('config',c),('checkpoint',ck),('metadata',ck.get('metadata'))]:
        if not isinstance(getattr(obj,'final_config_dict',obj),dict):
            continue
        seed=get(obj,'seed')
        if seed is not None:
            require(int(seed)==int(expected),f'MBHT {name} seed={seed}, students require {expected}')
            sources.append(name)
        for key,want in [('model','mbht'),('dataset','tmall_beh')]:
            value=get(obj,key)
            if isinstance(value,str):
                require(value.lower()==want,f'MBHT {name} {key}={value!r}, expected {want}')
    info=dict(weight_format=fmt or 'raw state_dict',seed_sources=sources,
              stored_seed=int(expected) if sources else None)
    return c,weights,info


def teacher_config(c,job,device,info):
    if hasattr(c,'final_config_dict'):
        info['config_source']='checkpoint'
        return c
    from recbole.config import Config
    yaml=Path(job['yaml'])
    if not yaml.is_file() and not job['explicit_yaml']:
        fallback=Path(job['repo'])/'MBHT.yaml'
        if fallback.is_file():
            print(f'WARNING: missing {yaml}, using {fallback}',flush=True)
            yaml=fallback
    print('Loading MBHT YAML:',yaml,flush=True)
    require(yaml.is_file(),f'Missing {yaml}. Pass --mbht-config /path/to/MBHT.yaml.')
    overrides=dict(c) if isinstance(c,dict) else {}
    for key in ('model','dataset','device','data_path'):
        overrides.pop(key,None)
    overrides.update(seed=int(job['seed']),gpu_id=device.index or 0,use_gpu=device.type=='cuda')
    info['config_source']=str(yaml)
    # Config may change CUDA_VISIBLE_DEVICES. Keep the parent's logical device numbering.
    visible=os.environ.get('CUDA_VISIBLE_DEVICES')
    try:
        return Config(model='MBHT',dataset='tmall_beh',config_file_list=[str(yaml)],
                      config_dict=overrides)
    finally:
        if visible is None:
            os.environ.pop('CUDA_VISIBLE_DEVICES',None)
        else:
            os.environ['CUDA_VISIBLE_DEVICES']=visible


def teacher_job(job_path):
    # Run in a different interpreter to isolate MBHT's bundled RecBole.
    job=json.loads(Path(job_path).read_text(encoding="utf8"))
    sys.path.insert(0,job["repo"])
    sys.argv=sys.argv[:1]
    import torch
    from recbole.data import create_dataset
    from recbole.utils import get_model, init_seed
    ck=load(Path(job["checkpoint"]))
    seed=int(job['seed'])
    c,weights,info=teacher_parts(ck,seed)
    device=torch.device(job['device'])
    if device.type=='cuda':
        torch.cuda.set_device(device)
    c=teacher_config(c,job,device,info)
    print('MBHT checkpoint:',info,flush=True)
    if not info['seed_sources']:
        print(f'WARNING: no stored MBHT seed. Using {seed} from students for initialization only. Verify the checkpoint against export logs.',flush=True)
    require(list(get(c,'benchmark_filename') or [])==['train','valid','test'],'MBHT split mismatch')
    base=Path(job_path).parent
    dataset_dir=base/'tmall_beh'
    dataset_dir.mkdir()
    for source in paths_for_data(Path(job['data'])):
        (dataset_dir/source.name.replace('mbht_taobao.', 'tmall_beh.')).symlink_to(source)
    # Both versions of RecBole expect the final dataset directory in the built Config.
    for k,v in dict(data_path=str(dataset_dir),device=device,save_dataset=False,
                    dataset_save_path=str(base/'tmp.pth'),save_dataloaders=False,
                    customized_eval=0).items():
        c[k]=v
    init_seed(int(seed),get(c,'reproducibility',True))
    tr,va,te=create_dataset(c).build()
    require((len(tr),len(va))==(462945,4991),'MBHT train/validation counts mismatch')
    s,y,x,_=records(te)
    require(mapping(te)==job['mapping'],'MBHT item ID mapping differs from the student mapping')
    model=get_model('MBHT')(c,tr)
    model.load_state_dict(weights,strict=True)
    model.to(device).eval()
    result=[]
    if not job['check']:
        with torch.no_grad():
            for i in range(0,len(s),job['batch']):
                batch=te.inter_feat[i:i+job['batch']].to(device)
                scores=model.full_sort_predict(batch).reshape(len(batch),te.item_num)
                result.extend(top(scores))
    else:
        result=[None]*len(s)
    dump(base/'teacher.json',dict(info=info,rows=[
        [sid,t,history_hash(h),v] for sid,t,h,v in zip(s,y,x.tolist(),result)]))


def run_teacher(a,device,ts,te,s,y,x):
    repo_candidates=[a.mbht_checkpoint.parent.parent,
        Path(__file__).resolve().parent.parent / 'mbht',a.project]
    if a.mbht_root:
        repo_candidates=[a.mbht_root]
    repo=next((d for d in repo_candidates if (d/'recbole/model/sequential_recommender/mbht.py').is_file()),None)
    if not repo and a.mbht_root:
        repo=a.mbht_root
    require(repo and repo.is_dir(),'MBHT project not found. Pass --mbht-root /path/to/MBHT-KDD22-main (directory containing recbole/).')
    print('MBHT project:',repo,flush=True)
    with tempfile.TemporaryDirectory(prefix='r53_mbht_') as td:
        base=Path(td)
        job=base/'job.json'
        dump(job,dict(yaml=str(a.mbht_config),explicit_yaml=a.explicit_yaml,seed=ts,repo=str(repo),data=str(a.data_dir),device=str(device),
                      mapping=mapping(te),check=a.check_only,checkpoint=str(a.mbht_checkpoint),batch=a.batch))
        proc=subprocess.run([a.mbht_python,str(Path(__file__).resolve()),'--internal-job',str(job)],cwd=str(repo),check=False)
        if proc.returncode:
            raise SystemExit(f'MBHT evaluation stopped (exit {proc.returncode}). See teacher error above.')
        payload=json.loads((base/'teacher.json').read_text(encoding='utf8'))
        rows=payload['rows']
    index={(sid,t,h):v for sid,t,h,v in rows}
    require(len(index)==len(rows)==len(s),'Teacher row count mismatch')
    keys=[(sid,t,history_hash(h)) for sid,t,h in zip(s,y,x.tolist())]
    require(set(keys)==set(index),'Test sessions, histories or targets differ between teacher and students')
    return [index[key] for key in keys],payload['info']


def seed_info(c):
    declared=get(c,'teacher_seed')
    found=set()
    for name in ['teacher_topk_path','teacher_trajectory_path','teacher_item_embedding_path','teacher_unified_prefix_topk_path']:
        if name=='teacher_unified_prefix_topk_path' and get(c,'model')==NAMES['rce_kd']:
            continue
        m=re.search(r'seed[_-]?(\d+)',Path(str(get(c,name))).name,re.I)
        if m:
            found.add(int(m.group(1)))
    if declared is not None:
        found.add(int(declared))
    return (next(iter(found)) if len(found)==1 else None),sorted(found)

def saved_dataset(c):
    value=get(c,'dataset')
    return value.strip() if isinstance(value,str) else ''


def split_hash(path):
    # Ignore line-ending and BOM differences, preserve row order and field text.
    h=hashlib.sha256()
    with path.open('r', encoding='utf-8-sig') as f:
        for line in f:
            h.update((line.rstrip('\r\n')+'\n').encode('utf8'))
    return h.hexdigest()


def split_issue(k,c,a,hashes):
    tag=saved_dataset(c)
    if tag=='mbht_taobao':
        return None
    raw=get(c,'dataset')
    detail=f"{k}: checkpoint dataset={raw!r}, saved data_path={get(c,'data_path')!r}; requested mbht_taobao at {a.data_dir}."
    if not re.fullmatch(r'[a-zA-Z0-9_.-]+',tag) or tag in ('.','..'):
        return detail+' Missing or invalid dataset identifier.'
    old=Path(str(get(c,'data_path') or '')).expanduser()
    if not old.is_absolute():
        old=a.project/old
    candidates=[old,old/tag,a.project/'dataset'/tag,a.data_dir.parent/tag,a.data_dir]
    override=getattr(a,k+'_source',None)
    if override is not None:
        candidates=[override]
    for directory in dict.fromkeys(candidates):
        paths=[directory/(tag+'.'+phase+'.inter') for phase in ('train','valid','test')]
        if not all(f.is_file() for f in paths):
            continue
        for original,local in zip(paths,paths_for_data(a.data_dir)):
            for path in (original,local):
                if path not in hashes:
                    hashes[path]=split_hash(path)
            if hashes[original]!=hashes[local]:
                return detail+f' Split mismatch: {original} vs {local}.'
        print(f'{k}: verified all three {tag} split files in {directory} against mbht_taobao.',flush=True)
        return None
    flag='--rce-source' if k=='rce_kd' else '--dped-source'
    return detail+f' Cannot verify alias. Use {flag} with the original directory containing {tag}.train.inter, {tag}.valid.inter and {tag}.test.inter.'


def student_limits(configs):
    limits={}
    for name,c in configs.items():
        value=get(c,'MAX_ITEM_LIST_LENGTH')
        print(f'{name}: MAX_ITEM_LIST_LENGTH={value!r} ({type(value).__name__})',flush=True)
        if isinstance(value,str) and value.strip().isdigit():
            value=int(value.strip())
        if isinstance(value,float) and value.is_integer():
            value=int(value)
        require(type(value) is int and value>0,
                f'{name}: missing or invalid MAX_ITEM_LIST_LENGTH={value!r}. Check the original student training config.')
        limits[name]=value
    require(len(set(limits.values()))==1,f'Student history limits differ: {limits}. Check the training logs and use matching checkpoints.')
    for name,c in configs.items():
        c['MAX_ITEM_LIST_LENGTH']=limits[name]
    return limits


def check_test_lengths(path,lengths,limit,width):
    with path.open(encoding='utf-8-sig') as f:
        header=[v.split(':')[0] for v in f.readline().strip().split(chr(9))]
        col=header.index('item_id_list')
        raw=[len(line.split(chr(9))[col].split()) for line in f if line.strip()]
    require(raw and len(raw)==len(lengths),'Raw and loaded test sizes differ')
    print(f'Test histories: raw max={max(raw)}, loaded max={max(lengths)}, tensor width={width}, student limit={limit}',flush=True)
    require(Counter(lengths)==Counter(min(n,200) for n in raw),
            f'Loaded histories differ from Tmall protocol (cap 200). Raw max={max(raw)}, loaded max={max(lengths)}, student limit={limit}. Check original split and training configuration.')
    return dict(raw_max=max(raw),loaded_max=max(lengths),tensor_width=int(width),student_limit=limit)


def students(a,device):
    import torch
    files={'rce_kd':a.rce_checkpoint,'dped':a.dped_checkpoint}
    checkpoints={k:load(v) for k,v in files.items()}
    configs={k:ck['config'] for k,ck in checkpoints.items()}
    ref=configs['dped']
    seed_map={}
    for k,c in configs.items():
        seed_map[k],observed=seed_info(c)
        print(f"{k}: student_seed={get(c,'seed')} teacher_seed={get(c,'teacher_seed')} "
              f"teacher_seed_evidence={observed} model={get(c,'model')}",flush=True)
        print(f"  dataset={get(c,'dataset')!r} data_path={get(c,'data_path')!r} "
              f"split={get(c,'benchmark_filename')!r}",flush=True)
        print("  Top-K:",get(c,'teacher_topk_path'),flush=True)
    ts=seed_map['dped']
    if ts is None or seed_map['rce_kd']!=ts:
        raise ValueError("Teacher seeds missing or conflicting. Check the training logs before selecting MBHT.")
    print("Required MBHT seed =",ts,flush=True)
    if get(ref,'seed')!=get(configs['rce_kd'],'seed'):
        print("WARNING: student seeds differ. This is not a matched-seed pair.",flush=True)
    limits=student_limits(configs)
    if a.mbht_checkpoint and not a.mbht_checkpoint.is_file():
        raise FileNotFoundError(a.mbht_checkpoint)
    paths_for_data(a.data_dir)
    hashes={}
    problems=[split_issue(k,c,a,hashes) for k,c in configs.items()]
    problems=[v for v in problems if v]
    if problems:
        for issue in problems:
            print('DATASET CHECK FAILED:',issue,flush=True)
        raise SystemExit('Seed inspection complete. Dataset compatibility NOT verified. No evaluation performed.')
    from recbole.data import create_dataset
    from recbole.utils import init_seed
    from mamba4rec_behavior_p3_state2 import Mamba4RecBehaviorP3State2 as Student
    meta={'models':{},'student_protocol':'full_padding_only','warnings':[]}
    for k,c in configs.items():
        require(get(c,'model')==NAMES[k],f"{k}: unexpected model {get(c,'model')}")
        old_dataset=get(c,'dataset')
        c['dataset']='mbht_taobao'
        for key in ('benchmark_filename','MAX_ITEM_LIST_LENGTH','ITEM_ID_FIELD','BEHAVIOR_SEQ_FIELD',
                    'USER_ID_FIELD','LIST_SUFFIX','ITEM_LIST_LENGTH_FIELD','load_col','alias_of_item_id'):
            require(get(c,key)==get(ref,key),'Inconsistent data field: '+key)
        c['device']=device
        c['gpu_id']=str(a.gpu)
        c['data_path']=str(a.data_dir.resolve())
        c['save_dataset']=False
        c['save_dataloaders']=False
        c['dataset_save_path']=str(a.out/'unused_dataset.pth')
        meta['models'][k]=dict(path=str(files[k]),saved_dataset=old_dataset,student_seed=get(c,'seed'),teacher_seed=get(c,'teacher_seed'),
                              epoch=checkpoints[k].get('epoch'),teacher_paths={p:str(get(c,p)) for p in
                              ['teacher_topk_path','teacher_trajectory_path','teacher_item_embedding_path']})
    require(list(get(ref,'benchmark_filename'))==['train','valid','test'],'Unexpected split')
    if limits['dped']!=200:
        meta['warnings'].append(f"Student limit {limits['dped']} differs from 200. Retained checkpoint setting. Check original training protocol.")
    if get(ref,'seed')!=get(configs['rce_kd'],'seed'):
        meta['warnings'].append('Different student seeds: not a matched-seed comparison.')
    meta['required_teacher_seed']=ts
    meta['warnings'].append('Matching teacher seeds do not guarantee checkpoint identity. Verify MBHT filename with teacher export logs.')
    for field in meta['models']['dped']['teacher_paths']:
        v=[get(c,field) for c in configs.values()]
        if all(v) and Path(v[0]).name!=Path(v[1]).name:
            meta['warnings'].append('Check divergent training cache names: '+field)
    init_seed(get(ref,'seed'),get(ref,'reproducibility'))
    tr,va,te=create_dataset(ref).build()
    require((len(tr),len(va))==(462945,4991),'Unexpected Tmall train/valid sizes')
    require(mapping(tr)==mapping(te),'Train/test item mapping mismatch')
    s,y,x,l=records(te)
    meta['history_check']=check_test_lengths(paths_for_data(a.data_dir)[2],l,limits['dped'],x.shape[1])
    repeat=[t in row for t,row in zip(y,x.tolist())]
    counts=Counter(tr.inter_feat['item_id'].cpu().tolist())
    require(te.inter_feat['item_length'].long().tolist()==l,'Sequence length mismatch')
    g,cut=groups(counts,te.item_num)
    meta.update(sessions=s,repeat=repeat,cutoff=cut,item_mapping_sha256=mapping(te))
    preds={}
    mode="full"
    for k,c in configs.items():
        # Both KD wrappers inherit the same full_sort_predict. Load every
        # inference tensor strictly. Training losses/projectors are unnecessary.
        model=Student(c,tr)
        state=checkpoints[k]['state_dict']
        keys=set(model.state_dict())
        require(not keys-set(state),'Missing student keys: '+str(keys-set(state)))
        meta['models'][k]['omitted_training_keys']=sorted(set(state)-keys)
        model.load_state_dict({key:state[key] for key in keys},strict=True)
        model.to(device).eval()
        preds[k]=[]
        if not a.check_only:
            with torch.no_grad():
                for i in range(0,len(s),a.batch):
                    j=i+a.batch
                    batch=te.inter_feat[i:j].to(device)
                    scores=model.full_sort_predict(batch).reshape(len(batch),te.item_num)
                    preds[k].extend(top(scores))
                    del scores, batch
        del model
    if device.type=='cuda':
        torch.cuda.empty_cache()
    if a.mbht_checkpoint:
        preds['teacher'],meta['teacher_details']=run_teacher(a,device,ts,te,s,y,x)
        meta['teacher_checkpoint']=str(a.mbht_checkpoint)
        print('MBHT weights and test rows checked.',flush=True)
    for w in meta['warnings']:
        print('WARNING:',w)
    if a.check_only:
        print('Student check passed. MBHT:', 'checked' if a.mbht_checkpoint else 'omitted', 'Tail cutoff:',cut)
        return
    a.out.mkdir(parents=True,exist_ok=False)
    analyse(a.out,y,g,preds,mode,meta)
    table(a.out/'item_groups.csv',[dict(internal_id=i,train_targets=counts[i],group=g[i]) for i in g])


def parse(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rce-checkpoint','--rce_checkpoint','--rce-pth',type=Path,required=True)
    p.add_argument('--dped-checkpoint','--dped_checkpoint','--dped-pth',type=Path,required=True)
    p.add_argument('--mbht-checkpoint','--mbht_checkpoint','--mbht-pth',type=Path,
                   help='Required for evaluation. Omit in student-only checks.')
    p.add_argument('--check-only','--checkonly','--check_only',action='store_true')
    p.add_argument('--rce-source',dest='rce_kd_source',type=Path,help='Original RCE training split folder if the dataset name differs')
    p.add_argument('--dped-source',type=Path,help='Original DPED training split folder if the dataset name differs')
    p.add_argument('--project',type=Path,default=ROOT)
    p.add_argument('--data-dir',type=Path,default=ROOT/'dataset/mbht_taobao')
    p.add_argument('--version',action='version',version='R53-v5')
    p.add_argument('--mbht-config','--mbht-yaml',type=Path,help='MBHT YAML for checkpoints without a RecBole Config')
    p.add_argument('--mbht-root',type=Path,help="MBHT root containing recbole/ (auto-detected by default)")
    p.add_argument('--mbht-python',default=sys.executable,help='Optional absolute path to MBHT Python interpreter')
    p.add_argument('--gpu','--gpu_id',type=int,default=0)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--out',type=Path,default=ROOT/'r53_results'/datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    a=p.parse_args(argv)
    if not a.check_only and not a.mbht_checkpoint:
        p.error('--mbht-checkpoint is required unless --check-only is set')
    for k in ('rce_checkpoint','dped_checkpoint','mbht_checkpoint','rce_kd_source','dped_source','data_dir','project','mbht_root','out'):
        if getattr(a,k) is not None:
            setattr(a,k,getattr(a,k).expanduser().resolve())
    a.explicit_yaml=a.mbht_config is not None
    a.mbht_config=(a.mbht_config or a.project/'teacher_unified_prefix_logits'/'MBHT.yaml').expanduser().resolve()
    require(a.batch>0,'Invalid batch size')
    return a


def main():
    print('[R53-v5] script =',Path(__file__).resolve(),flush=True)
    if len(sys.argv)==3 and sys.argv[1]=='--internal-job':
        return teacher_job(sys.argv[2])
    a=parse()
    sys.argv=sys.argv[:1]
    sys.path.insert(0,str(a.project))
    print('Data directory:',a.data_dir)
    print('MBHT YAML for config reconstruction:',a.mbht_config,flush=True)
    import torch
    device=torch.device('cuda:'+str(a.gpu) if torch.cuda.is_available() else 'cpu')
    if device.type=='cuda':
        torch.cuda.set_device(device)
    students(a,device)


if __name__=='__main__':
    main()
