"""Text only. Resolve exclusively by immutable Git object IDs and SHA-256."""
from pathlib import Path
import concurrent.futures as cf,json,re,sys,time,hashlib,urllib.request as u,urllib.error
def load(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,v):Path(p).write_text(json.dumps(v,indent=1,sort_keys=True),encoding='utf8')
def sha(b):return hashlib.sha256(b).hexdigest()
def url(row,s,key='sha'):
    rev=row[key]
    if not re.fullmatch('[0-9a-f]{40}',rev) or not re.fullmatch('[a-zA-Z0-9_./-]+',row['repo']+'/'+s) or '..' in s:raise ValueError('bad source')
    return 'https://raw.githubusercontent.com/'+row['repo']+'/'+rev+'/'+s
def urls(d):
    for n,h in d['hosts'].items():
        yield n,'manifest',url(h,h['manifest'])
        yield n,'license',url(h,h['license'])
    for n,r in d['data'].items():
        yield n,'vendor',url(d['hosts'][r['host']],r['vendor'])
        yield n,'license',url(dict(r,sha=r['tags'][r['tag']]),r['license'])
        for t,c in r['tags'].items():yield n,t,url(dict(r,sha=c),r.get('paths',{}).get(t,r['path']))
def fetch(base,record=False):
    base.mkdir(parents=True,exist_ok=True)
    registry={} if record else load('hashes09.json')
    def get(job):
        n,k,src=job
        if not record and src not in registry:return
        f=base/(sha(src.encode())+'.txt')
        if f.is_symlink():raise ValueError('link')
        if f.exists():b=f.read_bytes()
        else:
            for attempt in range(3):
                try:
                    with u.urlopen(src,timeout=15) as r:
                        if r.url!=src:raise ValueError('redirect')
                        b=r.read(600001)
                    break
                except urllib.error.HTTPError as e:
                    if e.code==404 and record:print(n,k,404,flush=True);return
                    if attempt==2:raise
                except OSError:
                    if attempt==2:raise
        if not 0<len(b)<=600000:raise ValueError('size')
        if not record and sha(b)!=registry[src]:raise ValueError('digest')
        if not f.exists():f.write_bytes(b)
        return src,sha(b)
    jobs=list(urls(load('sources09.json')))
    with cf.ThreadPoolExecutor(8) as pool:
        hits=dict(v for v in pool.map(get,jobs) if v)
    if record:save('hashes09.json',hits)
    else:assert hits==registry
    print(len(hits),len(jobs))
if __name__=='__main__':fetch(Path(sys.argv[1]),'--record' in sys.argv)
