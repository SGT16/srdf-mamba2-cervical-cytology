"""Read-only metadata helpers. No tensor, training, network or CUDA imports."""
from __future__ import annotations
import csv, hashlib, json, os, re
from pathlib import Path

MODELS = {
    'Full': 'srdf_mamba2_a5_hier',
    'Lite': 'srdf_mamba2_a7_fast',
    'PlainMamba-L1': 'plainmamba_l1',
    'Matched-PlainMamba': 'srdf_plainmamba_matched',
    'MaxViT-T': 'maxvit_tiny_tf_224',
}
SEEDS = [42, 123, 2025]
PROTOCOL_ALIASES = {
    'herlev': {'herlev', 'herlev_multiclass', 'Herlev-7'},
    'sipakmed': {'sipakmed', 'sipakmed_multiclass', 'SIPaKMeD-5'},
    'cric3': {'cric3', 'cric_cervix_three_class', 'CRIC-3'},
    'cric6': {'cric6', 'cric_cervix_multiclass', 'CRIC-6'},
    'riva': {'riva', 'riva_cell_binary', 'RIVA-2'},
}

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def write_json(path, data):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')

def portable_path(value, base=None):
    s=str(value)
    if os.name!='nt' and re.match(r'^[A-Za-z]:[\\/]',s):
        s='/mnt/'+s[0].lower()+'/'+s[3:].replace('\\','/')
    p=Path(s).expanduser()
    if not p.is_absolute() and base is not None:p=Path(base)/p
    return p.resolve()

def nested(obj, *keys):
    for k in keys:
        if not isinstance(obj,dict):return None
        obj=obj.get(k)
    return obj

def canonical_protocol(result):
    # Only explicit metadata values are mapped. Directory names are never evidence.
    values=[nested(result,'dataset',k) for k in ('slug','base_slug','name')]
    values += [nested(result,'data_config',k) for k in ('slug','base_slug','name','dataset')]
    matches=[name for name,aliases in PROTOCOL_ALIASES.items() if any(v in aliases for v in values)]
    return matches[0] if len(matches)==1 else None

def checkpoint_record(path, hash_file=True):
    p=Path(path).resolve();record={'checkpoint':str(p),'bytes':p.stat().st_size,
        'sha256':sha256(p) if hash_file else None,'metadata_origin':None,'metadata_errors':[]}
    result_path=p.parent/'result.json'; proof_path=p.parent/'completion.json'
    result={};proof={}
    if result_path.exists():
        try:result=read_json(result_path)
        except Exception as e:record['metadata_errors'].append('result.json: '+str(e))
        record.update(result_json=str(result_path),result_json_sha256=sha256(result_path),metadata_origin='adjacent result.json')
    if proof_path.exists():
        try:proof=read_json(proof_path)
        except Exception as e:record['metadata_errors'].append('completion.json: '+str(e))
        record.update(completion_json=str(proof_path),completion_json_sha256=sha256(proof_path))
    seed=result.get('training_seed',result.get('seed'))
    if result.get('training_seed') is not None and result.get('seed') is not None and result['training_seed']!=result['seed']:
        record['metadata_errors'].append('training_seed and seed disagree')
    image_size=nested(result,'data_config','image_size') or nested(result,'protocol_fingerprint_payload','data','image_size')
    record.update(model_key=result.get('model_name'),protocol=canonical_protocol(result),
        dataset_metadata=result.get('dataset'),seed=seed,fold=result.get('fold'),
        num_classes=nested(result,'dataset','num_classes'),class_names=nested(result,'dataset','class_names'),
        image_size=image_size,pretrained=result.get('pretrained'),status=result.get('status'),
        protocol_fingerprint=result.get('protocol_fingerprint'),
        core_code_sha256=nested(result,'protocol_fingerprint_payload','core_code_sha256'),
        trained_weights_evidence='result status ok + adjacent selected checkpoint' if result.get('status')=='ok' and p.name=='best.pt' else None,
        expected_checkpoint_sha256=nested(proof,'sha256',p.name),release_id=proof.get('release_id'))
    expected=record['expected_checkpoint_sha256']
    if expected and record['sha256'] and expected!=record['sha256']:
        record['metadata_errors'].append('Checkpoint SHA256 differs from completion.json')
    return record

def inventory(roots, protocol='herlev', fold=0, hash_all=False):
    records=[]; ancillary=[]; errors=[];seen=set()
    skip={'.git','.cervicalenv','.venv','venv','__pycache__','node_modules'}
    for root in roots:
        root=portable_path(root)
        if not root.is_dir():errors.append({'path':str(root),'error':'Project directory does not exist'});continue
        for directory,dirs,files in os.walk(root,followlinks=False):
            dirs[:]=[d for d in dirs if d not in skip]
            for name in files:
                p=Path(directory)/name
                if p.suffix.lower() in {'.pt','.pth','.ckpt','.safetensors'}:
                    try:
                        resolved=str(p.resolve())
                        if resolved in seen:continue
                        seen.add(resolved);r=checkpoint_record(p,hash_file=False)
                        candidate=(r['protocol']==protocol and r['fold']==fold and r['model_key'] in MODELS.values() and r['seed'] in SEEDS)
                        if hash_all or candidate:
                            r['sha256']=sha256(p)
                            if r['expected_checkpoint_sha256'] and r['expected_checkpoint_sha256']!=r['sha256']:
                                r['metadata_errors'].append('Checkpoint SHA256 differs from completion.json')
                        else:r['hash_not_computed']='Outside requested protocol/fold/model/seed; use --hash-all for all files'
                        records.append(r)
                        if candidate:print('Candidate:',r['model_key'],'seed',r['seed'],'fold',r['fold'],flush=True)
                    except Exception as e:errors.append({'path':str(p),'error':str(e)})
                elif name in {'result.json','completion.json','resolved_config.yaml','release.json','jobs.json'} or 'manifest' in name.lower():
                    try:ancillary.append({'path':str(p.resolve()),'bytes':p.stat().st_size,'sha256':sha256(p)})
                    except Exception as e:errors.append({'path':str(p),'error':str(e)})
    return {'schema_version':1,'requested_protocol':protocol,'requested_fold':fold,
        'roots':[str(portable_path(x)) for x in roots],'hash_policy':'all' if hash_all else 'requested candidates',
        'checkpoints':records,'metadata_files':ancillary,'scan_errors':errors}

def choose_mapping(inv, maxvit_pretrained=True):
    entries=[];problems=[]
    for label,key in MODELS.items():
        for seed in SEEDS:
            choices=[r for r in inv['checkpoints'] if r.get('model_key')==key and r.get('protocol')==inv['requested_protocol']
                and r.get('fold')==inv['requested_fold'] and r.get('seed')==seed and not r.get('metadata_errors')
                and r.get('trained_weights_evidence') and (key!=MODELS['MaxViT-T'] or r.get('pretrained') is maxvit_pretrained)]
            unique={r['sha256']:r for r in sorted(choices,key=lambda x:x['checkpoint'],reverse=True) if r.get('sha256')}
            if len(unique)==1:
                r=next(iter(unique.values()));entries.append({'label':label,**r})
            else:problems.append({'model':label,'seed':seed,'reason':'missing checkpoint' if not unique else 'multiple distinct checkpoints; choose explicitly',
                'candidates':[{'checkpoint':r['checkpoint'],'sha256':r['sha256'],'release_id':r.get('release_id')} for r in choices]})
    return {'schema_version':1,'protocol':inv['requested_protocol'],'fold':inv['requested_fold'],'seeds':SEEDS,
        'image_size':224,'batch_size':1,'precision':'bf16','warmup':30,'iterations':100,'input_count':8,
        'inputs':{'kind':'real_manifest','manifest':None,'path_column':'path','path_replacements':[]},
        'maxvit_pretrained':maxvit_pretrained,'entries':entries,'selection_problems':problems,
        'ready':not problems,'note':'No choice is made between different training series. Fill unresolved entries from inventory and clear selection_problems.'}

def validate_mapping(mapping, base=None, check_files=True):
    errors=[];rows=mapping.get('entries',[])
    for k in ('image_size','batch_size','warmup','iterations','input_count'):
        if not isinstance(mapping.get(k),int) or mapping[k]<1:errors.append(k+' must be a positive integer')
    if mapping.get('image_size')!=224:errors.append('This package is locked to the archived 224-pixel model setting')
    if mapping.get('precision') not in ('fp32','fp16','bf16'):errors.append('precision must be fp32, fp16 or bf16')
    expected={(k,s) for k in MODELS for s in SEEDS};actual=[]
    for row in rows:
        label=row.get('label');key=(label,row.get('seed'));actual.append(key)
        if MODELS.get(label)!=row.get('model_key'):errors.append('model label/key mismatch: '+str(key))
        if row.get('protocol')!=mapping.get('protocol') or row.get('fold')!=mapping.get('fold'):errors.append('protocol/fold mismatch: '+str(key))
        if row.get('image_size')!=mapping.get('image_size'):errors.append('image size missing/mismatch: '+str(key))
        if not isinstance(row.get('num_classes'),int) or row['num_classes']<2:errors.append('num_classes missing: '+str(key))
        if not isinstance(row.get('class_names'),list) or len(row['class_names'])!=row.get('num_classes'):errors.append('class_names missing/mismatch: '+str(key))
        if not row.get('trained_weights_evidence'):errors.append('trained checkpoint provenance missing: '+str(key))
        if not re.fullmatch(r'[0-9a-fA-F]{64}',str(row.get('sha256',''))):errors.append('exact checkpoint SHA256 required: '+str(key))
        if row.get('metadata_errors'):errors.append('unresolved metadata errors: '+str(key))
        if label=='MaxViT-T' and row.get('pretrained') is not mapping.get('maxvit_pretrained'):errors.append('MaxViT initialization mismatch')
        if check_files:
            p=portable_path(row.get('checkpoint',''),base)
            if not p.is_file():errors.append('Missing checkpoint: '+str(p));continue
            if sha256(p)!=row.get('sha256'):errors.append('Checkpoint changed: '+str(p))
            if row.get('result_json'):
                rp=portable_path(row['result_json'],base)
                if not rp.is_file() or sha256(rp)!=row.get('result_json_sha256'):errors.append('Result provenance missing/changed: '+str(rp));continue
                fresh=checkpoint_record(p,hash_file=False)
                for field in ('model_key','protocol','seed','fold','num_classes','class_names','image_size','pretrained'):
                    if fresh.get(field)!=row.get(field):errors.append('Metadata differs for '+str(key)+': '+field)
            elif row.get('metadata_origin')!='explicit user mapping':errors.append('Unverified checkpoint needs explicit user mapping provenance: '+str(key))
    if set(actual)!=expected or len(actual)!=len(expected):errors.append('Exactly five models x three distinct seeds are required')
    if rows and any((r.get('num_classes'),r.get('class_names'))!=(rows[0].get('num_classes'),rows[0].get('class_names')) for r in rows):errors.append('Class count/order differs between checkpoints')
    for label in MODELS:
        group=[r for r in rows if r.get('label')==label]
        if len(group)==3 and len({r.get('sha256') for r in group})!=3:errors.append('Three distinct seed checkpoints required for '+label)
    if mapping.get('selection_problems'):errors.append('Resolve selection_problems explicitly before measurement')
    if errors:raise ValueError('\n'.join(errors))
    return rows

def write_csv(path, rows):
    if not rows:return
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for row in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in row.items()})
