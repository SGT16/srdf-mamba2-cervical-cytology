"""Meaningful metadata/integrity tests. No torch import, GPU or training."""
import copy,json,tempfile,unittest,hashlib,contextlib,io,os
from pathlib import Path
from common import MODELS,SEEDS,checkpoint_record,choose_mapping,validate_mapping,write_json,sha256,inventory,portable_path

class MetadataTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='cpu_test_',dir=Path(__file__).parent)
        self.root=Path(self.temp.name);self.records=[]
        for label,key in MODELS.items():
            for seed in SEEDS:
                d=self.root/label/str(seed);d.mkdir(parents=True);p=d/'best.pt';p.write_bytes((key+str(seed)).encode())
                result={'status':'ok','model_name':key,'seed':seed,'training_seed':seed,'fold':0,'pretrained':key==MODELS['MaxViT-T'],
                    'dataset':{'slug':'herlev_multiclass','num_classes':7,'class_names':[str(i) for i in range(7)]},
                    'data_config':{'image_size':224}}
                write_json(d/'result.json',result);write_json(d/'completion.json',{'sha256':{'best.pt':sha256(p)}})
                self.records.append(checkpoint_record(p))
        self.inv={'checkpoints':self.records,'requested_protocol':'herlev','requested_fold':0}
        self.mapping=choose_mapping(self.inv)
    def tearDown(self):self.temp.cleanup()
    def test_exact_complete_mapping(self):
        self.assertTrue(self.mapping['ready']);self.assertEqual(len(validate_mapping(self.mapping)),15)
    def test_distinct_series_never_silently_selected(self):
        extra=copy.deepcopy(self.records[0]);extra['sha256']='f'*64;extra['checkpoint']='another/best.pt'
        inv=copy.deepcopy(self.inv);inv['checkpoints'].append(extra)
        chosen=choose_mapping(inv);self.assertFalse(chosen['ready']);self.assertIn('multiple distinct',chosen['selection_problems'][0]['reason'])
    def test_tampered_checkpoint_fails(self):
        Path(self.mapping['entries'][0]['checkpoint']).write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'Checkpoint changed'):validate_mapping(self.mapping)
    def test_class_order_mismatch_fails(self):
        m=copy.deepcopy(self.mapping);m['entries'][0]['class_names'].reverse()
        with self.assertRaisesRegex(ValueError,'Class count/order differs'):validate_mapping(m,check_files=False)
    def test_missing_seed_fails(self):
        m=copy.deepcopy(self.mapping);m['entries'].pop()
        with self.assertRaisesRegex(ValueError,'Exactly five models'):validate_mapping(m,check_files=False)
    def test_unknown_directory_name_is_not_metadata(self):
        p=self.root/'Lite'/'fake_seed_42.pt';p.write_bytes(b'not a trained checkpoint')
        r=checkpoint_record(p);self.assertIsNone(r['model_key']);self.assertIsNone(r['trained_weights_evidence'])
    def test_seed_conflict_is_reported(self):
        r=self.mapping['entries'][0];p=Path(r['result_json']);d=json.loads(p.read_text());d['seed']=99;write_json(p,d)
        row=checkpoint_record(r['checkpoint']);self.assertIn('training_seed and seed disagree',row['metadata_errors'])
    def test_duplicate_weights_across_seeds_fails(self):
        m=copy.deepcopy(self.mapping);m['entries'][1]['sha256']=m['entries'][0]['sha256']
        with self.assertRaisesRegex(ValueError,'distinct seed checkpoints'):validate_mapping(m,check_files=False)
    def test_pretrained_default_and_explicit_scratch_selection(self):
        inv=copy.deepcopy(self.inv)
        for row in self.records:
            if row['model_key']==MODELS['MaxViT-T']:
                other=copy.deepcopy(row);other['pretrained']=False
                other['checkpoint']='scratch/'+str(row['seed'])+'/best.pt'
                other['sha256']=hashlib.sha256(other['checkpoint'].encode()).hexdigest()
                inv['checkpoints'].append(other)
        preferred=choose_mapping(inv);scratch=choose_mapping(inv,maxvit_pretrained=False)
        self.assertTrue(preferred['ready']);self.assertTrue(scratch['ready'])
        self.assertTrue(all(r['pretrained'] for r in preferred['entries'] if r['label']=='MaxViT-T'))
        self.assertTrue(all(not r['pretrained'] for r in scratch['entries'] if r['label']=='MaxViT-T'))
    def test_parent_directory_scan_filters_by_explicit_metadata(self):
        unrelated=self.root/'another_project'/'herlev_in_folder_name';unrelated.mkdir(parents=True)
        (unrelated/'best.pt').write_bytes(b'unrelated task')
        result={'status':'ok','model_name':MODELS['Full'],'seed':42,'training_seed':42,'fold':0,'pretrained':False,
            'dataset':{'slug':'sipakmed_multiclass','num_classes':5,'class_names':[str(i) for i in range(5)]},'data_config':{'image_size':224}}
        write_json(unrelated/'result.json',result)
        with contextlib.redirect_stdout(io.StringIO()):found=inventory([self.root],protocol='herlev',fold=0)
        self.assertEqual(len(found['checkpoints']),16)
        selected=choose_mapping(found)
        self.assertTrue(selected['ready']);self.assertEqual(len(selected['entries']),15)
        self.assertTrue(all(r['protocol']=='herlev' for r in selected['entries']))
    @unittest.skipIf(os.name=='nt','Windows-to-WSL mapping applies only on a Linux/WSL host')
    def test_explicit_windows_paths_convert_to_wsl_without_root_guess(self):
        expected='/mnt/c/research/test image.png'
        self.assertEqual(portable_path('C:/research/test image.png').as_posix(),expected)
        self.assertEqual(portable_path(r'C:\research\test image.png').as_posix(),expected)
        linux='/home/USER/a-different-root/test image.png'
        self.assertEqual(portable_path(linux).as_posix(),linux)

if __name__=='__main__':unittest.main(verbosity=2)
