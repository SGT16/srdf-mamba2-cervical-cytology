"""GPU inference only: trained checkpoints, fresh workers, no downloads or fitting."""
from __future__ import annotations
import argparse, ast, contextlib, csv, datetime, gc, hashlib, importlib.metadata
import inspect, json, os, platform, statistics, subprocess, sys, textwrap, time, traceback, zipfile
from pathlib import Path
from common import MODELS,SEEDS,portable_path,read_json,sha256,validate_mapping,write_json,write_csv,measurement_jobs,collect_provenance_metadata

HERE=Path(__file__).resolve().parent

def verify_sources():
    manifest=read_json(HERE/'SOURCE_MANIFEST.json')
    for row in manifest['files']:
        if sha256(HERE/row['path'])!=row['sha256']:raise RuntimeError('Frozen source changed: '+row['path'])
    return manifest

def instrument_statistics(module):
    """Add a flag only to the existing diagnostic branch; preserve all model math."""
    changes=[]
    for name,cls in vars(module).copy().items():
        if not isinstance(cls,type) or cls.__module__!=module.__name__ or 'forward' not in cls.__dict__:continue
        old=cls.__dict__['forward'];source=textwrap.dedent(inspect.getsource(old))
        tree=ast.parse(source);changed=0
        for node in ast.walk(tree):
            if not isinstance(node,ast.If):continue
            exact=(isinstance(node.test,ast.UnaryOp) and isinstance(node.test.op,ast.Not)
                and isinstance(node.test.operand,ast.Attribute) and node.test.operand.attr=='training'
                and isinstance(node.test.operand.value,ast.Name) and node.test.operand.value.id=='self')
            body=ast.dump(ast.Module(body=node.body,type_ignores=[]))
            if exact and '_direction_sum' in body and "attr='cpu'" in body:
                node.test=ast.BoolOp(op=ast.And(),values=[node.test,
                    ast.Call(func=ast.Name(id='getattr',ctx=ast.Load()),args=[ast.Name(id='self',ctx=ast.Load()),
                        ast.Constant('_srdf_collect_direction_statistics'),ast.Constant(True)],keywords=[])])
                changed+=1
        if changed:
            if changed!=1:raise RuntimeError('Unexpected diagnostic branch layout: '+name)
            ast.fix_missing_locations(tree);scope={};exec(compile(tree,'<measurement diagnostic switch>','exec'),old.__globals__,scope)
            setattr(cls,'forward',scope['forward'])
            changes.append({'class':name,'original_forward_sha256':hashlib.sha256(source.encode()).hexdigest(),'changed_guard_count':changed})
    if len(changes)!=3:raise RuntimeError('Frozen SRDF diagnostic layout differs; refusing an unverified patch')
    return changes

def set_statistics(model,enabled):
    count=0
    for m in model.modules():
        if hasattr(m,'_direction_sum') and hasattr(m,'_direction_count'):
            m._srdf_collect_direction_statistics=enabled;m._direction_sum=None;m._direction_count=0;count+=1
    return count

def make_model(key,num_classes,image_size):
    from cervical_benchmark.models import create_model
    if key==MODELS['PlainMamba-L1']:
        from close_method import create_close_model
        return create_close_model(key,num_classes,image_size,pretrained=False)
    if key==MODELS['Matched-PlainMamba']:
        from matched_plainmamba import create_matched_model
        return create_matched_model(num_classes,image_size,pretrained=False)
    # Full, Lite and MaxViT start with constructors only; strict loading below replaces
    # every weight. pretrained=False prohibits external initialization/downloads.
    return create_model(key,num_classes,image_size,pretrained=False)[0]

def load_state(torch,path):
    if path.suffix=='.safetensors':
        from safetensors.torch import load_file
        state=load_file(str(path),device='cpu');kind='safetensors'
    else:
        state=torch.load(path,map_location='cpu',weights_only=True);kind='plain state_dict'
        if isinstance(state,dict):
            containers=[k for k in ('state_dict','model_state_dict') if k in state and isinstance(state[k],dict)]
            if len(containers)>1:raise ValueError('Ambiguous checkpoint container')
            if containers:state=state[containers[0]];kind=containers[0]
    if not isinstance(state,dict) or not state or not all(isinstance(v,torch.Tensor) for v in state.values()):
        raise ValueError('Expected a tensor-only model state_dict; no unsafe pickle fallback is allowed')
    if not all(torch.isfinite(v).all().item() for v in state.values() if v.is_floating_point()):
        raise ValueError('Non-finite checkpoint tensor')
    return state,kind

def prepare_inputs(mapping,out,synthetic=False):
    import torch
    size=mapping['image_size'];bs=mapping['batch_size'];count=mapping['input_count'];info=[]
    if synthetic:
        g=torch.Generator(device='cpu').manual_seed(24680)
        tensor=torch.randn((count,bs,3,size,size),generator=g)
        origin={'kind':'synthetic_cost_input','seed':24680,'accuracy_evaluation':False,'note':'Gaussian tensors; no clinical/accuracy inference'}
    else:
        import pandas as pd
        from PIL import Image
        from torchvision import transforms
        from torchvision.transforms import InterpolationMode
        cfg=mapping.get('inputs',{});value=cfg.get('manifest')
        if value:manifest=portable_path(value,Path(mapping['_mapping_path']).parent)
        else:
            full=next(r for r in mapping['entries'] if r['label']=='Full' and r['seed']==42)
            manifest=portable_path(full['checkpoint']).parent/'test_predictions.xlsx'
        if not manifest.is_file():raise FileNotFoundError('Real test manifest missing. Set inputs.manifest or explicitly choose --synthetic-inputs: '+str(manifest))
        expected_manifest=cfg.get('expected_manifest_sha256')
        if expected_manifest is not None and sha256(manifest)!=expected_manifest:
            raise ValueError('Input manifest differs from its archived SHA256: '+str(manifest))
        frame=pd.read_excel(manifest) if manifest.suffix.lower() in {'.xlsx','.xls'} else pd.read_csv(manifest)
        column=cfg.get('path_column','path')
        if column not in frame:raise ValueError('Manifest has no explicit image path column: '+column)
        if 'split' in frame:frame=frame.loc[frame['split'].astype(str).str.lower()=='test']
        paths=sorted(set(frame[column].dropna().astype(str)))
        if len(paths)<count*bs:raise ValueError('Not enough persisted test samples for the requested input_count x batch_size')
        tf=transforms.Compose([transforms.Resize(int(size/0.875),interpolation=InterpolationMode.BICUBIC),
            transforms.CenterCrop(size),transforms.ToTensor(),transforms.Normalize((.485,.456,.406),(.229,.224,.225))])
        images=[]
        for original in paths[:count*bs]:
            path=original
            for pair in cfg.get('path_replacements',[]):
                if path.startswith(pair['from']):path=pair['to']+path[len(pair['from']):];break
            p=portable_path(path,cfg.get('relative_to') or manifest.parent)
            if not p.is_file():raise FileNotFoundError('Image missing; use explicit inputs.path_replacements, never automatic relabeling: '+str(p))
            with Image.open(p) as im:images.append(tf(im.convert('RGB')))
            info.append({'original_manifest_path':original,'resolved_image_path':str(p),'sha256':sha256(p)})
        tensor=torch.stack(images).reshape(count,bs,3,size,size)
        origin={'kind':'persisted_test_manifest','manifest':str(manifest),'manifest_sha256':sha256(manifest),
            'selection':'lexicographically first unique test paths; not selected on prediction correctness',
            'transform':'Resize(int(224/0.875), bicubic), CenterCrop(224), RGB ToTensor, ImageNet mean/std',
            'images':info,'accuracy_evaluation':False}
    destination=out/'prepared_inputs.pt';torch.save(tensor,destination)
    origin.update(shape=list(tensor.shape),prepared_input_sha256=sha256(destination))
    write_json(out/'input_provenance.json',origin)
    return destination,origin

def percentile(v,p):
    v=sorted(v);i=(len(v)-1)*p;lo=int(i);hi=min(lo+1,len(v)-1)
    return v[lo]+(v[hi]-v[lo])*(i-lo)

def worker(args):
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA GPU is unavailable; measurement refused. No training fallback exists.')
    if args.device<0 or args.device>=torch.cuda.device_count():raise ValueError('CUDA device index is invalid')
    torch.cuda.set_device(args.device);device=torch.device('cuda',args.device)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    source=verify_sources();sys.path.insert(0,str(HERE/'code_snapshot'))
    import cervical_benchmark.models as definitions
    patches=instrument_statistics(definitions)
    config=read_json(args.job);rows=config['rows'];mapping=config['mapping'];mode=config['execution']
    precision=mapping['precision'];dtype={'fp16':torch.float16,'bf16':torch.bfloat16}.get(precision)
    if precision=='bf16' and not torch.cuda.is_bf16_supported():raise ValueError('GPU does not support requested bf16')
    def amp():return torch.autocast(device_type='cuda',dtype=dtype) if dtype is not None else contextlib.nullcontext()
    torch.cuda.init();gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
    initial=torch.cuda.memory_allocated(device);models=[];loaded=[]
    for row in rows:
        p=portable_path(row['checkpoint'])
        if sha256(p)!=row['sha256']:raise ValueError('Checkpoint changed after validation: '+str(p))
        model=make_model(row['model_key'],row['num_classes'],mapping['image_size'])
        state,kind=load_state(torch,p);model.load_state_dict(state,strict=True);del state
        parameter_count=sum(parameter.numel() for parameter in model.parameters())
        expected_parameters=row.get('expected_parameter_count')
        if expected_parameters is not None and (type(expected_parameters) is not int or parameter_count!=expected_parameters):
            raise ValueError('Parameter count differs from the archived architecture: '+row['label'])
        model.eval();model.to(device);models.append(model)
        loaded.append({'checkpoint':str(p),'sha256':row['sha256'],'seed':row['seed'],'fold':row['fold'],
            'trained_weights':True,'state_dict_format':kind,'parameter_count':parameter_count,
            'expected_parameter_count':expected_parameters,
            'manuscript_primary_identity_status':row.get('manuscript_primary_identity_status'),
            'cost_role':row.get('cost_role'),
            'result_json_sha256':row.get('result_json_sha256'),'core_code_sha256':row.get('core_code_sha256'),
            'metadata_origin':row.get('metadata_origin'),'trained_weights_evidence':row.get('trained_weights_evidence')})
    inp=portable_path(config['inputs']);
    if sha256(inp)!=config['input_sha256']:raise ValueError('Prepared input changed')
    cpu_inputs=torch.load(inp,map_location='cpu',weights_only=True)
    if list(cpu_inputs.shape)!=[mapping['input_count'],mapping['batch_size'],3,mapping['image_size'],mapping['image_size']]:raise ValueError('Input shape mismatch')
    inputs=[x.to(device) for x in cpu_inputs];del cpu_inputs
    equiv=[]
    with torch.inference_mode():
        for row,model in zip(rows,models):
            affected=set_statistics(model,True);max_abs=0.;all_equal=True
            rtol,atol=((1e-4,1e-5) if precision=='fp32' else ((1e-3,1e-4) if precision=='fp16' else (5e-3,1e-3)))
            for x in inputs:
                set_statistics(model,True)
                with amp():a=model(x)
                counts_on=[m._direction_count for m in model.modules() if hasattr(m,'_direction_count')]
                set_statistics(model,False)
                with amp():b=model(x)
                if not torch.isfinite(a).all().item() or not torch.isfinite(b).all().item():raise RuntimeError('Nonfinite inference output')
                if not torch.allclose(a,b,rtol=rtol,atol=atol) or not torch.equal(a.argmax(-1),b.argmax(-1)):
                    raise RuntimeError('Diagnostic switch changed logits/predicted class; no benchmark output is valid')
                if affected and (not all(c>0 for c in counts_on) or any(m._direction_count!=0 for m in model.modules() if hasattr(m,'_direction_count'))):
                    raise RuntimeError('Diagnostic switch did not control the intended counters')
                max_abs=max(max_abs,float((a.float()-b.float()).abs().max().item()));all_equal=all_equal and torch.equal(a,b)
                del a,b
            equiv.append({'seed':row['seed'],'affected_blocks':affected,'all_logits_bitwise_equal':all_equal,
                'max_absolute_logit_difference':max_abs,'rtol':rtol,'atol':atol,'argmax_equal':True,'passed':True})
            set_statistics(model,False)
        def forward(x):
            # Same probability output for single and ensemble; average in float32.
            with amp():probs=[model(x).float().softmax(dim=-1) for model in models]
            return torch.stack(probs,dim=0).mean(dim=0)
        for i in range(mapping['warmup']):
            y=forward(inputs[i%len(inputs)]);del y
        torch.cuda.synchronize();gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
        steady=torch.cuda.memory_allocated(device);torch.cuda.reset_peak_memory_stats(device)
        cuda_ms=[];wall_ms=[];start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
        for i in range(mapping['iterations']):
            x=inputs[i%len(inputs)];torch.cuda.synchronize();t=time.perf_counter_ns();start.record()
            y=forward(x);end.record();end.synchronize();wall_ms.append((time.perf_counter_ns()-t)/1e6)
            cuda_ms.append(float(start.elapsed_time(end)));del y
        torch.cuda.synchronize();peak=torch.cuda.max_memory_allocated(device);reserved=torch.cuda.max_memory_reserved(device)
    versions={}
    for name in ['torch','torchvision','timm','mamba-ssm','numpy','einops','safetensors']:
        try:versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:versions[name]=None
    row={'model':rows[0]['label'],'protocol':mapping['protocol'],'fold':mapping['fold'],'execution':mode,
        'models_loaded':len(models),'seeds':[r['seed'] for r in rows],'trained_weights':True,
        'initialization_pretrained':rows[0].get('pretrained'),
        'manuscript_primary_identity_status':rows[0].get('manuscript_primary_identity_status'),
        'cost_role':rows[0].get('cost_role'),
        'measurement_scope':mapping.get('measurement_scope','complete_five_model_panel'),
        'parameters_per_model':[x['parameter_count'] for x in loaded],'batch_size':mapping['batch_size'],
        'image_size':mapping['image_size'],'num_classes':rows[0]['num_classes'],'precision':precision,
        'warmup':mapping['warmup'],'iterations':mapping['iterations'],'input_kind':config['input_kind'],
        'cuda_mean_ms':statistics.mean(cuda_ms),'cuda_sd_ms':statistics.stdev(cuda_ms) if len(cuda_ms)>1 else 0.,
        'cuda_median_ms':statistics.median(cuda_ms),'cuda_p95_ms':percentile(cuda_ms,.95),
        'wall_mean_ms':statistics.mean(wall_ms),'wall_sd_ms':statistics.stdev(wall_ms) if len(wall_ms)>1 else 0.,
        'baseline_before_model_mib':initial/2**20,'steady_model_and_inputs_mib':steady/2**20,
        'peak_allocated_absolute_mib':peak/2**20,'peak_allocated_delta_vs_before_model_mib':(peak-initial)/2**20,
        'temporary_peak_above_steady_mib':(peak-steady)/2**20,'peak_reserved_mib':reserved/2**20,
        'direction_statistics_in_timing':False,'fresh_process':True,'worker_pid':os.getpid(),
        'timed_scope':'GPU-resident images -> per-model probabilities -> float32 probability average; excludes I/O and preprocessing',
        'gpu':torch.cuda.get_device_name(device),'cuda_runtime':torch.version.cuda,'versions':versions,
        'checkpoint_records':loaded,'diagnostic_equivalence':equiv,'diagnostic_patches':patches,
        'frozen_source_manifest_sha256':sha256(HERE/'SOURCE_MANIFEST.json'),'cuda_samples_ms':cuda_ms,'wall_samples_ms':wall_ms,
        'python':sys.version,'platform':platform.platform(),'status':'complete'}
    write_json(args.result,row)

def report_zip(out):
    destination=out.parent/(out.name+'_report.zip')
    with zipfile.ZipFile(destination,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file() and p.suffix.lower() in {'.json','.csv','.txt','.log','.yaml','.yml'}:z.write(p,p.relative_to(out))
    return destination

def run(args):
    mapping_path=portable_path(args.mapping);mapping=read_json(mapping_path)
    mapping['_mapping_path']=str(mapping_path);out=portable_path(args.out)
    use_plan=getattr(args,'use_measurement_plan',False)
    if out.exists() and any(out.iterdir()):raise FileExistsError('Choose a new empty output directory: '+str(out))
    out.mkdir(parents=True,exist_ok=True)
    write_json(out/'request.json',{'mapping_path':str(mapping_path),'mapping_sha256':sha256(mapping_path),
        'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'training':False,
        'use_measurement_plan':use_plan})
    try:
        required=getattr(args,'require_maxvit_initialization',None)
        if required is not None and mapping.get('maxvit_pretrained') is not (required=='pretrained'):
            raise ValueError('Mapping MaxViT initialization differs from the explicitly requested '+required+' panel')
        verify_sources();rows=validate_mapping(mapping,mapping_path.parent,check_files=True,use_measurement_plan=use_plan)
        jobs=measurement_jobs(mapping,use_plan)
        for row in rows:row['checkpoint']=str(portable_path(row['checkpoint'],mapping_path.parent))
        write_json(out/'validated_mapping.json',mapping)
        metadata=collect_provenance_metadata(mapping,out,mapping_path.parent)
        write_json(out/'measurement_plan.json',{'jobs':jobs,'expected_conditions':len(jobs),
            'full_panel_expected_conditions':10,'use_measurement_plan':use_plan,
            'skipped_conditions':mapping.get('skipped_conditions',[]) if use_plan else []})
        import torch
        if not torch.cuda.is_available():raise RuntimeError('CUDA is unavailable in this Python environment; use the original CUDA training environment. No CPU timing substitute or training is run.')
        inputs,origin=prepare_inputs(mapping,out,args.synthetic_inputs)
        records=[];failures=[]
        for job_spec in jobs:
            label=job_spec['label'];execution=job_spec['execution']
            selected=[next(row for row in rows if row['label']==label and row['seed']==seed) for seed in job_spec['seeds']]
            slug=label.lower().replace('-','_')+'_'+execution;job=out/(slug+'_job.json');result=out/(slug+'_result.json')
            write_json(job,{'mapping':mapping,'rows':selected,'execution':execution,'inputs':str(inputs),
                'input_sha256':origin['prepared_input_sha256'],'input_kind':origin['kind']})
            command=[sys.executable,str(HERE/'measure.py'),'_worker','--job',str(job),'--result',str(result),'--device',str(args.device)]
            env=os.environ.copy();env.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
            print('Measuring',label,execution,'seeds',job_spec['seeds'],'(inference only)',flush=True)
            with (out/(slug+'.log')).open('w',encoding='utf-8') as log:
                completed=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,env=env,check=False)
            if completed.returncode or not result.exists():failures.append({'model':label,'execution':execution,'log':slug+'.log','exit_code':completed.returncode})
            else:
                r=read_json(result)
                if r.get('status')=='complete':records.append(r)
                else:failures.append(r)
        summary=[{k:v for k,v in r.items() if k not in {'cuda_samples_ms','wall_samples_ms','checkpoint_records','diagnostic_patches','diagnostic_equivalence','versions'}} for r in records]
        write_csv(out/'inference_summary.csv',summary);write_json(out/'inference_summary.json',records)
        complete=len(records)==len(jobs) and not failures
        write_json(out/'status.json',{'status':('complete_for_declared_plan' if use_plan else 'complete') if complete else 'incomplete',
            'completed_conditions':len(records),'expected_conditions':len(jobs),'failures':failures,
            'complete_for_declared_plan':complete,'full_panel_complete':bool(complete and not use_plan),
            'full_panel_expected_conditions':10,'use_measurement_plan':use_plan,
            'measurement_scope':mapping.get('measurement_scope','complete_five_model_panel') if use_plan else 'complete_five_model_panel',
            'skipped_conditions':mapping.get('skipped_conditions',[]) if use_plan else [],
            'unavailable_checkpoints':mapping.get('selection_problems',[]) if use_plan else [],
            'training_started':False,'accuracy_evaluated':False,'input_provenance':origin,
            'provenance_metadata_files':len(metadata['files']),
            'note':'Results describe measured implementations, not an isolated causal contribution of Mamba-2 or fusion. Cost-probe identity is retained per checkpoint; missing ensembles were not measured.'})
        print('Report ZIP:',report_zip(out));return 0 if complete else 2
    except Exception as exc:
        write_json(out/'status.json',{'status':'blocked','error':str(exc),'training_started':False,'cuda_measurements_complete':False,
            'use_measurement_plan':use_plan,'full_panel_complete':False})
        (out/'error.log').write_text(traceback.format_exc(),encoding='utf-8')
        print('Measurement blocked:',exc);print('Diagnostic ZIP:',report_zip(out));return 2

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    runp=sub.add_parser('run');runp.add_argument('--mapping',required=True);runp.add_argument('--out',required=True)
    runp.add_argument('--device',type=int,default=0);runp.add_argument('--synthetic-inputs',action='store_true')
    runp.add_argument('--require-maxvit-initialization',choices=['pretrained','scratch'])
    runp.add_argument('--use-measurement-plan',action='store_true',help='Explicitly run the seven declared available-weight jobs; does not complete the ten-condition panel')
    wp=sub.add_parser('_worker');wp.add_argument('--job',required=True);wp.add_argument('--result',required=True);wp.add_argument('--device',type=int,default=0)
    a=p.parse_args()
    if a.command=='run':return run(a)
    try:worker(a);return 0
    except Exception as exc:
        write_json(a.result,{'status':'failed','error':str(exc),'training_started':False});traceback.print_exc();return 2
if __name__=='__main__':raise SystemExit(main())
