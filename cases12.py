"""True Git edits. The direct parent blob and older distinct states on the same path."""
from git12 import *
from collections import defaultdict
import io
def batch(p,ids):
    def read(flag,ids):
        return subprocess.run(['git','-C',str(p),'cat-file',flag],input=('\n'.join(ids)+'\n').encode(),
            stdout=subprocess.PIPE,check=True,timeout=45).stdout
    if not ids:return {}
    good=[q for q,kind,n in (s.split() for s in read('--batch-check',ids).decode().splitlines())
          if kind=='blob' and 512<=int(n)<=65536]
    if not good:return {}
    stream=io.BytesIO(read('--batch',good))
    out={}
    for h in good:
        oid,kind,size=stream.readline().decode().split()
        b=stream.read(int(size))
        if oid!=h or stream.read(1)!=b'\n':raise ValueError('bad batch')
        if sha1blob(b)!=oid:raise ValueError('invalid blob')
        try:b.decode('utf-8-sig')
        except UnicodeError:continue
        out[h]=b
    return out
def sha1blob(b):
    import hashlib
    return hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
def inventory(base,n,head):
    p=base/sha(n.encode())[:16]
    data=git(p,'log','--first-parent','--diff-merges=first-parent','--format=commit %H %P',
             '--no-renames','--raw','--no-abbrev','-155',head)
    return p,data

def candidates(base,n,head):
    p,data=inventory(base,n,head)
    paths=defaultdict(list)
    for line in data.decode('utf8','replace').splitlines():
        if line.startswith('commit '):
            ids=line.split()[1:]
        elif line.startswith(':') and len(ids)>1:
            desc,_,path=line.partition('\t')
            if not re.fullmatch(r'[a-zA-Z0-9_./-]+\.py',path):continue
            parts=path.lower().split('/')
            if any(x in ('tests','test','testing','examples','docs','benchmarks','vendor','_vendor','migrations','fixtures') for x in parts):continue
            if parts[-1] in ('setup.py','__init__.py','conftest.py') or parts[-1].startswith('test_') or 'version' in parts[-1]:continue
            _,_,old,new,op=desc.split()
            paths[path].append((ids,old,new,op))
    choices=[]
    for path,hist in paths.items():
        for j,(ids,old,new,op) in enumerate(hist):
            if len(ids)!=2 or op!='M':continue
            refs=[]
            expected=new
            for parents,a,b,flag in hist[j:]:
                if flag!='M' or expected!=b:break
                expected=a
                if a not in refs and a!=new:refs.append(a)
                if len(refs)==5:break
            if len(refs)==5 and refs[0]==old:
                choices.append(dict(commit=ids[0],parent=ids[1],path=path,query=new,refs=refs))
    choices=sorted(choices,key=lambda r:sha((r['commit']+r['path']).encode()))[:120]
    blobs=batch(p,sorted({h for r in choices for h in [r['query'],*r['refs']]}))
    result=[]
    for r in choices:
        if all(h in blobs for h in [r['query'],*r['refs']]) and not any(t['commit']==r['commit'] for t in result):
            a,b=blobs[r['query']],blobs[r['refs'][0]]
            if b''.join(a.split())==b''.join(b.split()):continue
            if not set(a.splitlines()).intersection(b.splitlines())-{b''}:continue
            result.append(r)
        if len(result)==12:break
    return result,len(data)
if __name__=='__main__':
    root=Path(sys.argv[1])
    pins=load('pins12.json')
    def run(n):
        rows,size=candidates(root,n,pins[n])
        return n,dict(cases=rows,log_bytes=size)
    with cf.ThreadPoolExecutor(5) as pool:d=dict(pool.map(run,pins))
    save('results/cases12.json',d)
    print(len(d),sum(len(v['cases']) for v in d.values()),sum(len(v['cases'])>=4 for v in d.values()))
    print([n for n,v in d.items() if len(v['cases'])<4])
