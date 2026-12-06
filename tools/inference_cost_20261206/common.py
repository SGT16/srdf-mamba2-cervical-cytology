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
    'cric3': {'cric3', 'cric_cervix', 'cric_cervix_three_class', 'CRIC-3'},
    'cric6': {'cric6', 'cric_cervix', 'cric_cervix_multiclass', 'CRIC-6'},
    'riva': {'riva', 'riva_cell', 'riva_cell_binary', 'RIVA-2'},
}
PROTOCOL_CLASS_COUNTS = {'herlev': 7, 'sipakmed': 5, 'cric3': 3, 'cric6': 6, 'riva': 2}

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
    # Require explicit dataset metadata and the target class count together.
    # A shared base_slug alone cannot turn a binary task into a multiclass task.
    count=nested(result,'dataset','num_classes')
    if type(count) is not int:return None
    values=[nested(result,'dataset',k) for k in ('slug','base_slug','name')]
    values += [nested(result,'data_config',k) for k in ('slug','base_slug','name','dataset')]
    recognized=[]
    for value in values:
        if not isinstance(value,str):continue
        candidates={name for name,aliases in PROTOCOL_ALIASES.items() if value in aliases}
        if candidates:recognized.append(candidates)
    if not recognized:return None
    matches=set.intersection(*recognized)
    matches={name for name in matches if PROTOCOL_CLASS_COUNTS[name]==count}
    qualifiers=[nested(result,section,'protocol') for section in ('dataset','data_config')]
    for qualifier in qualifiers:
        if qualifier=='binary' and count!=2:return None
        if qualifier=='multiclass' and count<=2:return None
        if qualifier=='three_class_bethesda_grade' and count!=3:return None
    return next(iter(matches)) if len(matches)==1 else None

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
    records=[]; ancillary=[]; errors=[];seen=set();seen_metadata=set()
    def walk_error(error):
        errors.append({'path':str(error.filename or ''),'error':str(error),'operation':'directory traversal'})
    skip={'.git','.cervicalenv','.venv','venv','__pycache__','node_modules'}
    for root in roots:
        root=portable_path(root)
        if not root.is_dir():errors.append({'path':str(root),'error':'Project directory does not exist'});continue
        for directory,dirs,files in os.walk(root,followlinks=False,onerror=walk_error):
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
                    try:
                        resolved=str(p.resolve())
                        if resolved in seen_metadata:continue
                        seen_metadata.add(resolved)
                        ancillary.append({'path':resolved,'bytes':p.stat().st_size,'sha256':sha256(p)})
                    except Exception as e:errors.append({'path':str(p),'error':str(e)})
    return {'schema_version':1,'requested_protocol':protocol,'requested_fold':fold,
        'roots':[str(portable_path(x)) for x in roots],'hash_policy':'all' if hash_all else 'requested candidates',
        'checkpoints':records,'metadata_files':ancillary,'scan_errors':errors}

def choose_mapping(inv, maxvit_pretrained=True):
    entries=[];problems=[]
    if inv.get('scan_errors'):
        problems.append({'model':'Inventory','seed':None,'reason':'Scan errors require review; one or more requested paths could not be fully read',
            'candidates':[],'scan_errors':inv['scan_errors']})
    for label,key in MODELS.items():
        for seed in SEEDS:
            choices=[r for r in inv['checkpoints'] if r.get('model_key')==key and r.get('protocol')==inv['requested_protocol']
                and r.get('num_classes')==PROTOCOL_CLASS_COUNTS.get(inv['requested_protocol'])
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

def measurement_jobs(mapping, use_measurement_plan=False):
    """Return only explicitly requested jobs; a partial panel needs an opt-in flag."""
    if not use_measurement_plan:
        return [{'label':label,'execution':execution,'seeds':([SEEDS[0]] if execution=='single' else list(SEEDS))}
                for label in MODELS for execution in ('single','ensemble')]
    errors=[];plan=mapping.get('measurement_plan');rows=mapping.get('entries',[])
    if mapping.get('measurement_scope')!='available_trained_checkpoint_cost':
        errors.append('Explicit available_trained_checkpoint_cost scope is required')
    if mapping.get('ready') is not False:
        errors.append('Partial inventory must remain ready=false for the full panel')
    if not isinstance(plan,list):raise ValueError('measurement_plan must be an explicit list')
    required_jobs={(label,'single') for label in MODELS}|{('Full','ensemble'),('MaxViT-T','ensemble')}
    seen_jobs=[];selected=set();normalized=[]
    for job in plan:
        if not isinstance(job,dict):errors.append('Each measurement job must be an object');continue
        label=job.get('label');execution=job.get('execution');seeds=job.get('seeds')
        if label not in MODELS or execution not in ('single','ensemble'):
            errors.append('Unknown measurement job: '+str((label,execution)));continue
        seen_jobs.append((label,execution))
        if not isinstance(seeds,list) or not seeds or any(type(seed) is not int or seed not in SEEDS for seed in seeds):
            errors.append('Explicit known integer seeds required for '+str((label,execution)));continue
        if len(set(seeds))!=len(seeds):errors.append('Duplicate seed in measurement job: '+label)
        if execution=='single':
            available=[seed for seed in SEEDS if any(r.get('label')==label and r.get('seed')==seed for r in rows)]
            if len(seeds)!=1:errors.append('Single job must have exactly one seed: '+label)
            elif not available or seeds[0]!=available[0]:
                errors.append('Single seed must follow fixed available priority 42,123,2025: '+label)
        elif seeds!=SEEDS:
            errors.append('Ensemble requires ordered seeds 42,123,2025: '+label)
        selected.update((label,seed) for seed in seeds)
        normalized.append({'label':label,'execution':execution,'seeds':list(seeds)})
    if set(seen_jobs)!=required_jobs or len(seen_jobs)!=len(required_jobs):
        errors.append('Declared scope requires exactly five single jobs and Full/MaxViT-T ensembles (seven jobs)')
    actual=[(r.get('label'),r.get('seed')) for r in rows]
    if set(actual)!=selected or len(actual)!=len(selected):
        errors.append('Mapping entries must exactly match the unique checkpoints used by the declared plan')
    all_targets={(label,seed) for label in MODELS for seed in SEEDS}
    missing=all_targets-set(actual);problem_keys=[]
    problems=mapping.get('selection_problems')
    if not isinstance(problems,list):errors.append('Original missing selection_problems must be retained')
    else:
        for problem in problems:
            if not isinstance(problem,dict):errors.append('Invalid inventory selection problem');continue
            key=(problem.get('model'),problem.get('seed'));problem_keys.append(key)
            if problem.get('reason')!='missing checkpoint' or problem.get('candidates')!=[] or key not in missing:
                errors.append('Only missing checkpoints unused by the plan may remain unresolved: '+str(key))
        if set(problem_keys)!=missing or len(problem_keys)!=len(missing):
            errors.append('Retain exactly all unavailable full-panel checkpoints in selection_problems')
    expected_skips={label for label in MODELS if (label,'ensemble') not in required_jobs}
    skips=mapping.get('skipped_conditions');skip_labels=[]
    if not isinstance(skips,list):errors.append('Explicit skipped_conditions are required')
    else:
        for skipped in skips:
            if not isinstance(skipped,dict):errors.append('Invalid skipped condition');continue
            label=skipped.get('label');skip_labels.append(label)
            expected_missing=[seed for seed in SEEDS if (label,seed) in missing]
            if label not in expected_skips or skipped.get('execution')!='ensemble' or skipped.get('missing_seeds')!=expected_missing:
                errors.append('Skipped ensemble must report its actual missing seeds: '+str(label))
        if set(skip_labels)!=expected_skips or len(skip_labels)!=len(expected_skips):
            errors.append('Exactly the three unavailable ensembles must be disclosed')
    for row in rows:
        label=row.get('label');identity=row.get('manuscript_primary_identity_status');role=row.get('cost_role')
        if label=='Lite':
            if identity!='unverified' or role!='historical_trained_cost_probe':
                errors.append('Lite must retain its unverified primary identity and historical cost-probe role')
        elif identity!='primary_run_verified_by_archived_hash':
            errors.append('Archived primary-run identity status is required for '+str(label))
    if errors:raise ValueError('\n'.join(errors))
    return normalized


def collect_provenance_metadata(mapping, output_dir, base=None):
    """Copy bounded metadata only from selected records and explicit provenance files."""
    output_dir=Path(output_dir);destination=output_dir/'provenance';destination.mkdir(parents=True,exist_ok=True)
    requests=[]
    for row in mapping.get('entries',[]):
        label=str(row.get('label','model'))+'_seed_'+str(row.get('seed'))
        if row.get('result_json'):
            requests.append({'label':label+'_result','path':row['result_json'],
                'sha256':row.get('result_json_sha256'),'required':True})
        config=portable_path(row.get('checkpoint',''),base).parent/'resolved_config.yaml'
        requests.append({'label':label+'_resolved_config','path':str(config),
            'sha256':row.get('resolved_config_sha256'),'required':bool(row.get('resolved_config_sha256'))})
    explicit=mapping.get('provenance_files',[])
    if not isinstance(explicit,list):raise ValueError('provenance_files must be a list')
    requests.extend(explicit)
    if len(requests)>40:raise ValueError('Too many provenance metadata files')
    records=[];total=0;limit=2*1024*1024
    for index,request in enumerate(requests):
        if not isinstance(request,dict) or not isinstance(request.get('path'),str):
            raise ValueError('Explicit metadata source path required')
        path=portable_path(request['path'],base);expected=request.get('sha256');required=request.get('required',True)
        if type(required) is not bool:raise ValueError('Metadata required flag must be boolean')
        if path.suffix.lower() not in ('.json','.yaml','.yml'):
            raise ValueError('Only JSON/YAML metadata sources may be collected: '+str(path))
        if expected is not None and not re.fullmatch(r'[0-9a-fA-F]{64}',str(expected)):
            raise ValueError('Invalid expected metadata SHA256: '+str(path))
        if required and not expected:raise ValueError('Required metadata needs an exact expected SHA256: '+str(path))
        record={'label':request.get('label'),'source':str(path),'expected_sha256':expected,'required':required}
        if not path.is_file():
            if required:raise FileNotFoundError('Required provenance metadata missing: '+str(path))
            record['status']='optional_file_not_present';records.append(record);continue
        if path.stat().st_size>limit:raise ValueError('Provenance metadata exceeds 2 MiB limit: '+str(path))
        with path.open('rb') as stream:data=stream.read(limit+1)
        if len(data)>limit:raise ValueError('Provenance metadata exceeds 2 MiB limit: '+str(path))
        digest=hashlib.sha256(data).hexdigest()
        if expected and digest!=expected:raise ValueError('Provenance metadata changed: '+str(path))
        total+=len(data)
        if total>16*1024*1024:raise ValueError('Total provenance metadata exceeds 16 MiB limit')
        slug=re.sub(r'[^A-Za-z0-9_.-]+','_',str(request.get('label','metadata')))[:100]
        target=destination/(str(index).zfill(2)+'_'+slug+path.suffix.lower());target.write_bytes(data)
        record.update(status='copied',sha256=digest,bytes=len(data),report_path=str(target.relative_to(output_dir)))
        records.append(record)
    manifest={'metadata_only':True,'training_started':False,'files':records,'copied_bytes':total,
        'per_file_limit_bytes':limit,'total_limit_bytes':16*1024*1024}
    write_json(output_dir/'provenance_metadata.json',manifest)
    return manifest


def validate_mapping(mapping, base=None, check_files=True, use_measurement_plan=False):
    errors=[];rows=mapping.get('entries',[])
    if mapping.get('protocol') not in PROTOCOL_CLASS_COUNTS:errors.append('Unsupported study protocol')
    for k in ('image_size','batch_size','warmup','iterations','input_count'):
        if not isinstance(mapping.get(k),int) or mapping[k]<1:errors.append(k+' must be a positive integer')
    if mapping.get('image_size')!=224:errors.append('This package is locked to the archived 224-pixel model setting')
    if mapping.get('precision') not in ('fp32','fp16','bf16'):errors.append('precision must be fp32, fp16 or bf16')
    expected={(k,s) for k in MODELS for s in SEEDS};actual=[]
    if use_measurement_plan:
        try:
            jobs=measurement_jobs(mapping,True)
            expected={(job['label'],seed) for job in jobs for seed in job['seeds']}
        except ValueError as exc:errors.append(str(exc))
    for row in rows:
        label=row.get('label');key=(label,row.get('seed'));actual.append(key)
        if MODELS.get(label)!=row.get('model_key'):errors.append('model label/key mismatch: '+str(key))
        if row.get('protocol')!=mapping.get('protocol') or row.get('fold')!=mapping.get('fold'):errors.append('protocol/fold mismatch: '+str(key))
        if row.get('image_size')!=mapping.get('image_size'):errors.append('image size missing/mismatch: '+str(key))
        if not isinstance(row.get('num_classes'),int) or row['num_classes']<2:errors.append('num_classes missing: '+str(key))
        if row.get('num_classes')!=PROTOCOL_CLASS_COUNTS.get(mapping.get('protocol')):errors.append('Class count does not match study protocol: '+str(key))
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
    if set(actual)!=expected or len(actual)!=len(expected):
        errors.append('Declared measurement plan checkpoints do not match' if use_measurement_plan else 'Exactly five models x three distinct seeds are required')
    if rows and any((r.get('num_classes'),r.get('class_names'))!=(rows[0].get('num_classes'),rows[0].get('class_names')) for r in rows):errors.append('Class count/order differs between checkpoints')
    for label in MODELS:
        group=[r for r in rows if r.get('label')==label]
        if len(group)==3 and len({r.get('sha256') for r in group})!=3:errors.append('Three distinct seed checkpoints required for '+label)
    if mapping.get('selection_problems') and not use_measurement_plan:errors.append('Resolve selection_problems explicitly before measurement')
    if errors:raise ValueError('\n'.join(errors))
    return rows

def write_csv(path, rows):
    if not rows:return
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for row in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in row.items()})
