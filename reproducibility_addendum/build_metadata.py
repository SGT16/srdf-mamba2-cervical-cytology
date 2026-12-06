"""Build path-sanitized reproducibility metadata from a local study release.
No images, predictions, checkpoints or training code are copied.
"""
from pathlib import Path
import argparse,csv,hashlib,json,re,zipfile

def load(path):return json.loads(path.read_text(encoding='utf-8'))
def save(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def h(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write_csv(path,fields,records):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(records)

def main(study,out,repo_snapshot=None):
    out.mkdir(exist_ok=True,parents=True)
    analysis=study/'analysis';src=analysis/'followup60_dec3/source/proje'
    release=load(src/'release.json');base=load(src/'base/scripts/revision_210_release.json')
    verified=[]
    for name,root,manifest in [('matched_control_release',src,release),('frozen_base_release',src/'base',base)]:
        for rel,expected in sorted(manifest['files'].items()):
            p=(root/rel).resolve()
            if not p.is_relative_to(root.resolve()):raise ValueError('Source path outside declared source root')
            actual=h(p)
            if actual!=expected:raise ValueError('Source hash mismatch: '+rel)
            verified.append({'manifest':name,'path':p.relative_to(study.resolve()).as_posix(),'recorded_sha256':expected,'observed_sha256':actual,'matched':True})
    write_csv(out/'source_manifest_verification.csv',list(verified[0]),verified)
    v=load(analysis/'followup60_dec3/verification/verification.json')
    assert h(src/'release.json')==v['release_sha256']
    assert h(src/'base/scripts/revision_210_release.json')==v['frozen_base_release_sha256']
    same=[]
    for f in ['engine.py','data.py','metrics.py','profiling.py']:
        key='src/cervical_benchmark/'+f
        assert release['files']['base/'+key]==base['files'][key]
        same.append({'source_file':key,'sha256':base['files'][key],'matches_between_supplied_manifests':True})

    raw=rows(analysis/'tables/training_runs_epochs_and_parameters.csv')
    summary=load(study/'verification/seed_epoch_source_checks.json')
    registry=[]
    by_seed={42:0,123:0,2025:0};by_role={};by_group={}
    group={'Original':'base_run_records','Revision (210)':'factorial_and_reference_controls','Follow-up (60)':'standalone_and_pretraining_comparisons','Matched-block and CRIC-3 repeat (60)':'matched_block_and_control_repetition'}
    for x in raw:
        seed=int(x['seed']);fold=int(x['fold']);by_seed[seed]+=1
        role={'Primary':'primary','Historical Full sensitivity':'full_training_repeat','CRIC-3 B2/B3 repeat':'sharing_fusion_control_repeat'}[x['analysis_set']]
        record_group=group[x['series']];by_role[role]=by_role.get(role,0)+1;by_group[record_group]=by_group.get(record_group,0)+1
        canonical='srdf_mamba2_a5_hier' if x['model']=='Full_historical' else x['model']
        expid='__'.join([record_group,x['dataset'],x['model'],f'seed{seed}',f'fold{fold}'])
        status='per_run_source_hash_ledger_not_in_reduced_package'
        manifest=''
        if x['series']=='Revision (210)':
            status='frozen_base_source_manifest_verified;per_run_binding_not_reaudited'
            manifest='analysis/followup60_dec3/source/proje/base/scripts/revision_210_release.json'
        elif x['series']=='Follow-up (60)':status='implementation_sources_present;per_run_binding_not_reaudited'
        elif x['series']=='Matched-block and CRIC-3 repeat (60)':
            status='release_sources_verified;supplied_60_run_audit_present'
            manifest='analysis/followup60_dec3/source/proje/release.json'
        registry.append({'experiment_id':expid,'protocol':x['protocol'],'record_model_id':x['model'],'model_id':canonical,'initialization':'ImageNet-1K' if canonical=='maxvit_pretrained' else 'scratch','analysis_role':role,'record_group':record_group,'seed':seed,'fold':fold,'selected_epoch':x['selected_epoch'],'epochs_completed':x['epochs_completed'],'best_validation_macro_F1':x['best_validation_macro_F1'],'total_parameters':x['total_parameters'],'trainable_parameters':x['trainable_parameters'],'source_manifest':manifest,'source_binding_status':status,'checkpoint_status':'not_in_inspected_study_package'})
    assert len(registry)==len({x['experiment_id'] for x in registry})==1965
    assert by_role['primary']==1875 and by_role['full_training_repeat']==60 and by_role['sharing_fusion_control_repeat']==30
    assert by_seed=={42:655,123:655,2025:655}
    assert len({(x['protocol'],x['model_id'],x['initialization']) for x in registry if x['analysis_role']=='primary'})==125
    registry.sort(key=lambda x:(x['protocol'],x['model_id'],x['analysis_role'],x['record_group'],x['seed'],x['fold']))
    write_csv(out/'experiment_registry.csv',list(registry[0]),registry)
    blocks=[{'analysis_role':'primary','condition_sets':125,'runs_per_condition':15,'training_records':1875,'included_in_1965_total':True},{'analysis_role':'full_training_repeat','condition_sets':4,'runs_per_condition':15,'training_records':60,'included_in_1965_total':True},{'analysis_role':'sharing_fusion_control_repeat','condition_sets':2,'runs_per_condition':15,'training_records':30,'included_in_1965_total':True},{'analysis_role':'separate_RIVA_patch_group_sensitivity','condition_sets':13,'runs_per_condition':15,'training_records':195,'included_in_1965_total':False}]
    write_csv(out/'experiment_blocks.csv',list(blocks[0]),blocks)

    # Only file names are scanned; no pickle/checkpoint loading or archive extraction.
    weight_suffix={'.pt','.pth','.ckpt','.safetensors'};weights=[];zip_scanned=[]
    for p in study.rglob('*'):
        if p.is_file() and p.suffix.lower() in weight_suffix:weights.append(p.relative_to(study).as_posix())
        if p.is_file() and p.suffix.lower()=='.zip':
            with zipfile.ZipFile(p) as z:
                weights += [p.relative_to(study).as_posix()+'!'+n for n in z.namelist() if Path(n).suffix.lower() in weight_suffix]
            zip_scanned.append(p.relative_to(study).as_posix())
    assert not weights,'Unexpected weights present: inspect before completing the addendum'
    write_csv(out/'checkpoint_inventory.csv',['relative_path','size_bytes','sha256','model','protocol','seed','fold','class_order_verified','load_verified'],[])
    repo_evidence=None
    if repo_snapshot:
        tree=load(repo_snapshot/'TREE.json')
        assert tree.get('truncated') is False
        blobs={x['path']:x for x in tree['tree'] if x['type']=='blob'}
        inspected=[]
        for name in ['README.md','docs/REPRODUCIBILITY.md','configs/profiles.yaml','src/cervical_benchmark/models.py','src/cervical_benchmark/engine.py','src/cervical_benchmark/data.py','src/cervical_benchmark/metrics.py']:
            data=(repo_snapshot/name).read_bytes()
            actual=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
            assert actual==blobs[name]['sha']
            local=src/'base'/name
            inspected.append({'path':name,'git_blob_sha1':actual,'git_blob_verified':True,'sha256':hashlib.sha256(data).hexdigest(),'byte_identical_to_supplied_base_file':bool(local.exists() and data==local.read_bytes())})
        models=(repo_snapshot/'src/cervical_benchmark/models.py').read_text()
        profiles=(repo_snapshot/'configs/profiles.yaml').read_text()
        repo_evidence={'repository_url':'https://github.com/SGT16/srdf-mamba2-cervical-cytology','commit':tree['sha'],'tracked_files':len(blobs),'tree_complete':True,'inspected_files':inspected,'observed_scope_gaps':{'profile_includes_large_annotated_tct':'large_annotated_tct' in profiles,'B6_registry_available':'b6_independent_mean' in models,'matched_PlainMamba_factory_available':'srdf_plainmamba_matched' in models,'matched_control_script_tracked':any('matched_plainmamba.py' in p for p in blobs),'source_followup60_script_tracked':any(p.endswith('/followup60.py') for p in blobs),'project_LICENSE_tracked':'LICENSE' in blobs},'checkpoint_files_tracked':sum(Path(p).suffix.lower() in weight_suffix for p in blobs),'does_not_claim_all_repository_files_executed_or_tested':True,'snapshot_audit_modified_repository':False}
        save(out/'public_repository_snapshot.json',repo_evidence)
    coverage={
      'scope':'Local study-release evidence and, when supplied, an explicitly identified read-only public repository snapshot.',
      'training_registry':{'records':1965,'primary_conditions':125,'primary_records':1875,'repeat_records':90,'records_by_seed':by_seed,'records_by_group':by_group,'source':'analysis/tables/training_runs_epochs_and_parameters.csv','source_sha256':h(analysis/'tables/training_runs_epochs_and_parameters.csv')},
      'base_fit_source_coverage':{'base_records':1635,'exact_core_source_matches_reported_in_earlier_audit':855,'unavailable_source_snapshots_reported_in_earlier_audit':780,'evidence_level':'Previously reported project audit; per-run core-hash ledger is not included in the reduced release. These counts were not independently reverified here.','per_run_855_780_assignment_available':False},
      'additional_records':{'count':330,'composition':[210,60,60],'all_330_record_metadata_present':True,'selected_epoch_check':'The study reports selection equal to the earliest maximum validation macro-F1 for these 330 fits. No new raw-history audit for all 330 was performed here.','machine_readable_last_60_confirmation':v['all_fits_match_earliest_maximum_validation_macro_F1'],'confirmation_source':'analysis/followup60_dec3/verification/verification.json','all_330_source_hash_binding_claimed':False},
      'current_source_manifests':{'matched_control_source_files':len(release['files']),'base_source_files':len(base['files']),'all_listed_digests_rechecked':True,'matched_control_manifest_sha256':h(src/'release.json'),'frozen_base_manifest_sha256':h(src/'base/scripts/revision_210_release.json'),'common_core_sources':same,'does_not_reconstruct_unavailable_base_sources':True},
      'checkpoints':{'physical_and_direct_zip_member_checkpoint_files_found':0,'direct_zip_archives_scanned':zip_scanned,'nested_archive_members_recursively_scanned':False,'supplied_last_60_weight_files':v['weight_files'],'hashes_in_completion_records_do_not_establish_weight_file_availability':True,'local_results_directories_not_inspected':True,'online_snapshot':repo_evidence},
      'privacy':{'copied_images':0,'copied_predictions':0,'copied_weights':0,'absolute_personal_paths_in_registry':False,'patient_or_cell_identifiers_in_registry':False},
      'actions':{'training_started':False,'GPU_measurements_performed':False,'uploaded_by_metadata_builder':False,'repository_license_created':False}}
    save(out/'source_coverage.json',coverage)
    print(json.dumps({'registry_records':len(registry),'verified_source_entries':len(verified),'source_files_copied':0,'checkpoint_files_found':0,'reported_855_780_reverified':False}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--study-root',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--repo-snapshot',type=Path)
    a=p.parse_args();main(a.study_root.resolve(),a.output_dir.resolve(),a.repo_snapshot.resolve() if a.repo_snapshot else None)
