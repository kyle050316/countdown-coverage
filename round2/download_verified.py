"""Fetch public official Qwen files; verify against pinned Hugging Face hashes."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
from pathlib import Path
import time
import requests

parser=argparse.ArgumentParser()
parser.add_argument('--root',type=Path,default=Path('/workspace/countdown-round2-20261108'))
ROOT=parser.parse_args().root
manifest=json.loads((ROOT/'code/model_manifest.json').read_text())
destination=ROOT/'model'/(manifest['repo'].split('/')[-1]+'-'+manifest['revision'])
destination.mkdir(parents=True,exist_ok=True)


def valid(path,item):
    if not path.exists() or path.stat().st_size!=item['size']:return False
    h=hashlib.sha256() if 'lfs' in item else hashlib.sha1()
    if 'lfs' not in item:h.update(f"blob {item['size']}\0".encode())
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()==(item['lfs']['sha256'] if 'lfs' in item else item['blobId'])


def fetch(item):
    name=item['rfilename'];final=destination/name
    if valid(final,item):return
    urls=[f"https://modelscope.cn/models/{manifest['repo']}/resolve/master/{name}",
          f"https://hf-mirror.com/{manifest['repo']}/resolve/{manifest['revision']}/{name}"]
    for index,url in enumerate(urls):
        temp=final.with_suffix(final.suffix+'.partial')
        try:
            with requests.get(url,stream=True,timeout=(20,60)) as response:
                response.raise_for_status()
                total=0;last=time.monotonic()
                with temp.open('wb') as f:
                    for chunk in response.iter_content(4*1024*1024):
                        f.write(chunk);total+=len(chunk)
                        if time.monotonic()-last>15:
                            print('DOWNLOAD',name,total,item['size'],flush=True);last=time.monotonic()
            if not valid(temp,item):raise ValueError('Pinned upstream file hash mismatch')
            temp.replace(final)
            print('VERIFIED',name,item['size'],'source',index,flush=True)
            return
        except Exception as e:
            print('SOURCE_FAILED',name,index,type(e).__name__,flush=True)
    raise RuntimeError('No verified download for '+name)


with ThreadPoolExecutor(3) as pool:list(pool.map(fetch,manifest['files']))
(ROOT/'model.json').write_text(json.dumps({'repo':manifest['repo'],'revision':manifest['revision'],'path':str(destination),'all_files_hash_verified':True},indent=2))
print('MODEL_READY',str(destination),flush=True)
