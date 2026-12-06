"""Make/verify a sorted SHA-256 inventory of a chosen local directory or ZIP.
Standard library only. Reads files sequentially, does not load checkpoints,
extract archives, upload data, change the source tree, or execute model code.
"""
from pathlib import Path, PurePosixPath
import argparse, csv, hashlib, json, zipfile

CHECKPOINT_SUFFIXES={'.pt','.pth','.ckpt','.safetensors'}
SKIP_PARTS={'.git','.venv','venv','__pycache__'}
def digest(stream):
    h=hashlib.sha256()
    for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def is_checkpoint(path):
    p=PurePosixPath(path)
    return p.suffix.lower() in CHECKPOINT_SUFFIXES or p.name in {'pytorch_model.bin','model.bin'}
def inventory(root,excluded):
    rows=[]
    if root.is_dir():
        for p in sorted(root.rglob('*'),key=lambda x:x.relative_to(root).as_posix()):
            rel=p.relative_to(root)
            if p.is_symlink() or not p.is_file() or any(s in SKIP_PARTS for s in rel.parts) or p.resolve() in excluded:continue
            with p.open('rb') as f: sha=digest(f)
            rows.append({'path':rel.as_posix(),'size_bytes':p.stat().st_size,'sha256':sha})
        kind='directory'
    elif zipfile.is_zipfile(root):
        with zipfile.ZipFile(root) as z:
            infos=sorted((x for x in z.infolist() if not x.is_dir()),key=lambda x:x.filename)
            if len({x.filename for x in infos})!=len(infos):raise ValueError('Duplicate ZIP member paths')
            for info in infos:
                rel=PurePosixPath(info.filename)
                if rel.is_absolute() or '..' in rel.parts:raise ValueError('Unsafe archive member path')
                if any(s in SKIP_PARTS for s in rel.parts):continue
                with z.open(info) as f:sha=digest(f)
                rows.append({'path':rel.as_posix(),'size_bytes':info.file_size,'sha256':sha})
        kind='zip'
    else:raise ValueError('The chosen root must be a directory or ZIP file')
    return {'schema_version':1,'scope':kind,'hash_algorithm':'SHA-256','nested_archives_expanded':False,'files':rows}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--checkpoint-inventory',type=Path)
    ap.add_argument('--verify',type=Path,help='Compare against a previously saved manifest')
    args=ap.parse_args()
    excluded={args.output.resolve()}
    for p in [args.checkpoint_inventory,args.verify]:
        if p is not None:excluded.add(p.resolve())
    result=inventory(args.root.resolve(),excluded)
    if args.verify:
        old=json.loads(args.verify.read_text(encoding='utf-8'))
        oldfiles=old['files'] if isinstance(old,dict) else old
        expected={x['path']:(x['size_bytes'],x['sha256']) for x in oldfiles}
        current={x['path']:(x['size_bytes'],x['sha256']) for x in result['files']}
        if expected!=current:
            changed=sorted(k for k in expected.keys()&current.keys() if expected[k]!=current[k])
            raise SystemExit(json.dumps({'verified':False,'missing':sorted(expected.keys()-current.keys()),'added':sorted(current.keys()-expected.keys()),'changed':changed}))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    checkpoints=[x for x in result['files'] if is_checkpoint(x['path'])]
    if args.checkpoint_inventory:
        args.checkpoint_inventory.parent.mkdir(parents=True,exist_ok=True)
        with args.checkpoint_inventory.open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f);w.writerow(['relative_path','size_bytes','sha256','model','protocol','seed','fold','class_order_verified','load_verified'])
            for x in checkpoints:w.writerow([x['path'],x['size_bytes'],x['sha256'],'','','','','not_checked','not_checked'])
    print(json.dumps({'files':len(result['files']),'checkpoint_files':len(checkpoints),'nested_archives_expanded':False,'verified_against_manifest':bool(args.verify)}))

if __name__=='__main__':main()
