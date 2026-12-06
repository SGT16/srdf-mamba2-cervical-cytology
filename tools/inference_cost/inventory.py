"""CPU and disk only. Reads checkpoints as bytes; never unpickles or changes them."""
import argparse,zipfile
from pathlib import Path
from common import inventory,choose_mapping,write_json,write_csv

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',action='append',required=True,help='Repeat for multiple explicit project directories')
    p.add_argument('--protocol',choices=['herlev','sipakmed','cric3','cric6','riva'],default='herlev')
    p.add_argument('--fold',type=int,default=0)
    p.add_argument('--out',default='measurement_results')
    p.add_argument('--hash-all',action='store_true',help='Also hash unrelated checkpoints (can be much more disk I/O)')
    initialization=p.add_mutually_exclusive_group()
    initialization.add_argument('--maxvit-pretrained',dest='maxvit_pretrained',action='store_true',help='Select ImageNet-initialized, cytology-fine-tuned MaxViT (default)')
    initialization.add_argument('--maxvit-scratch',dest='maxvit_pretrained',action='store_false',help='Explicitly select scratch-trained MaxViT instead')
    p.set_defaults(maxvit_pretrained=True)
    a=p.parse_args();out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=True)
    inv=inventory(a.root,a.protocol,a.fold,a.hash_all);mapping=choose_mapping(inv,a.maxvit_pretrained)
    write_json(out/'checkpoint_inventory.json',inv);write_csv(out/'checkpoint_inventory.csv',inv['checkpoints'])
    write_json(out/'checkpoint_mapping.json',mapping)
    with zipfile.ZipFile(out/'inventory_report.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in ['checkpoint_inventory.json','checkpoint_inventory.csv','checkpoint_mapping.json']:
            if (out/name).exists():z.write(out/name,name)
    print('Read-only inventory complete:',len(inv['checkpoints']),'checkpoints')
    print('Mapping:',out/'checkpoint_mapping.json')
    print('Inventory report:',out/'inventory_report.zip')
    if mapping['selection_problems']:
        print('Measurement not ready. Missing/ambiguous selections:')
        for item in mapping['selection_problems']:print(' ',item['model'],item['seed'],item['reason'])
        return 2
    print('All 15 trained checkpoints selected by exact metadata and SHA256. No training was run.')
    return 0
if __name__=='__main__':raise SystemExit(main())
