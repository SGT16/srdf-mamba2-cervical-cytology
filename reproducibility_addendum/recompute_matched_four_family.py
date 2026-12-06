"""CPU-only reproduction of Full/Lite versus backbone-matched PlainMamba.

Usage:
  OPENBLAS_NUM_THREADS=1 python recompute_matched_four_family.py \
      --analysis-root /path/to/analysis --output-dir /path/to/results

Requires NumPy, pandas and scikit-learn; uses archived probabilities, not weights.
The analysis directory must contain data/*_all_models.npz and followup60_dec3/.
"""
from pathlib import Path
import argparse, hashlib, importlib.util, json, sys
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

def main(analysis_root, output_dir):
    source=analysis_root/'followup60_dec3/analyze_followup60.py'
    spec=importlib.util.spec_from_file_location('archived_followup',source)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    assert mod.B==50000
    records=[];provenance=[]
    for ds,protocol in [('herlev','Herlev-7'),('sipakmed','SIPaKMeD-5')]:
        old=analysis_root/'data'/f'{ds}_all_models.npz'
        new=analysis_root/'followup60_dec3'/f'{ds}__srdf_plainmamba_matched.npz'
        r=np.load(old,allow_pickle=False);f=np.load(new,allow_pickle=False)
        assert len(np.unique(r['sample_id']))==len(r['sample_id'])
        assert len(np.unique(f['sample_id']))==len(f['sample_id'])==len(r['sample_id'])
        ix=pd.Index(f['sample_id']).get_indexer(r['sample_id'])
        assert (ix>=0).all() and len(np.unique(ix))==len(ix)
        for k in ['sample_id','group','fold','y']: assert np.array_equal(f[k][ix],r[k])
        assert np.array_equal(r['seeds'],[42,123,2025]) and np.array_equal(r['seeds'],f['seeds'])
        assert np.array_equal(r['classes'].astype(str),f['classes'])
        models=r['models'].tolist()
        data={'Full':r['p'][models.index('srdf_mamba2_a5_hier')],
              'Lite':r['p'][models.index('srdf_mamba2_a7_fast')],
              'Matched':f['probs'][:,ix,:]}
        points,draws=mod.group_bootstrap(data,r['y'],r['group'])
        for i,arm in enumerate(['Full','Lite']):
            values=100*(draws[:,i]-draws[:,2])
            lo,hi,adjlo,adjhi=np.quantile(values,[.025,.975,.00625,.99375])
            seed_diff=[100*(f1_score(r['y'],data[arm][s].argmax(1),average='macro')-f1_score(r['y'],data['Matched'][s].argmax(1),average='macro')) for s in range(3)]
            records.append({'dataset':ds,'protocol':protocol,'model_a':arm,'model_b':'Backbone-matched PlainMamba','difference_pp':100*(points[i]-points[2]),'ci95_low_pp':lo,'ci95_high_pp':hi,'adjusted_low_pp':adjlo,'adjusted_high_pp':adjhi,'family':'backbone_matched_full_lite_4','comparisons_in_family':4,'per_interval_confidence_pct':98.75,'bootstrap_replicates':50000,'source_groups':len(np.unique(r['group'])),'samples':len(r['y']),'seed42_difference_pp':seed_diff[0],'seed123_difference_pp':seed_diff[1],'seed2025_difference_pp':seed_diff[2]})
        for p in [old,new]:provenance.append({'file':str(p.relative_to(analysis_root)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
    out=pd.DataFrame(records)
    output_dir.mkdir(parents=True,exist_ok=True)
    expected=output_dir/'matched_comparisons_four_family_full_precision.csv'
    if not expected.exists():
        expected=Path(__file__).resolve().parent/'data/matched_comparisons_four_family_full_precision.csv'
    checked=False
    if expected.exists():
        original=pd.read_csv(expected)
        assert out[['protocol','model_a']].equals(original[['protocol','model_a']])
        fields=['difference_pp','ci95_low_pp','ci95_high_pp','adjusted_low_pp','adjusted_high_pp','seed42_difference_pp','seed123_difference_pp','seed2025_difference_pp']
        assert np.allclose(out[fields],original[fields],rtol=0,atol=1e-10)
        checked=True
    out.to_csv(output_dir/'recomputed_matched_four_family.csv',index=False)
    meta={'analysis':'Exploratory four-comparison family: Full and Lite versus matched PlainMamba on two protocols.','draws':50000,'source_group_bootstrap_seed':42,'familywise_alpha':.05,'individual_interval_coverage':.9875,'training_weights_splits_and_seeds_fixed':True,'retraining_performed':False,'GPU_used':False,'prepared_table_numbers_reproduced':checked,'source_files':provenance,'statistical_function':str(source.relative_to(analysis_root)),'statistical_function_sha256':hashlib.sha256(source.read_bytes()).hexdigest()}
    (output_dir/'matched_bootstrap_reproduction.json').write_text(json.dumps(meta,indent=2))
    print(out[['protocol','model_a','difference_pp','ci95_low_pp','ci95_high_pp','adjusted_low_pp','adjusted_high_pp']].to_string(index=False))
    print('Prepared table reproduced:',checked)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--analysis-root',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args();main(args.analysis_root,args.output_dir)
