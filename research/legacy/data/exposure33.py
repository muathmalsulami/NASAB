from bench31 import *
import subprocess,io
from collections import Counter
ROOT=Path('../../work/git12')
LIMIT=8192

def dirs(r):
    parents={p.rpartition('/')[0] for p in r['paths']}
    allpaths=set(parents)
    for d in parents:
        while d:
            d=d.rpartition('/')[0]
            allpaths.add(d)
    return sorted(allpaths,key=lambda d:(d not in parents,len(d),d)),parents

def fetch(job):
    repo,group=job
    keys=sorted({rev+':'+d for i,r,k in group for d in dirs(r)[0] for rev in ([r['commit'],*r['ids']] )})
    assert all('\n' not in k and '\r' not in k for k in keys)
    buf=io.BytesIO(subprocess.run(['git','-C',str(ROOT/sha(repo.encode())[:16]),'cat-file','--batch'],
        input=('\n'.join(keys)+'\n').encode(),stdout=subprocess.PIPE,check=True).stdout)
    cache={}
    for key in keys:
        h,kind,n=buf.readline().split()
        assert kind==b'tree' and len(h)==40
        raw=buf.read(int(n));assert buf.read(1)==b'\n'
        table={};pos=0
        while pos<len(raw):
            l=raw.index(b'\0',pos)
            mode,name=raw[pos:l].split(b' ',1)
            table[name]=(mode,raw[l+1:l+21])
            pos=l+21
        cache[key]=(len(raw),table)
    out=[]
    for i,r,k in group:
        ds,parents=dirs(r);items=[]
        for d in ds:
            qa,q=cache[r['commit']+':'+d];ca,c=cache[k+':'+d]
            paid=d in parents
            omit={p[len(d)+bool(d):].split('/')[0].encode() for p in r['paths'] if not d or p.startswith(d+'/')}
            a=np.zeros(44)
            refs=[cache[rev+':'+d][1] for rev in r['ids']]
            for name in set().union(q,*refs)-omit:
                h=[t.get(name) for t in refs]
                churn=len(set(h))-1
                dist=h.count(c.get(name))
                fresh=q.get(name) not in h
                off=q.get(name)!=c.get(name)
                a[16+churn]+=1
                a[32:38]+=[h[u]!=h[w] for u in range(4) for w in range(u+1,4)]
                a[38:42]+=[q.get(name)!=t for t in h]
                a[42]+=off and churn>0
                a[43]+=churn
                a[20+churn]+=fresh
                a[24+dist-1]+=off
                a[28]+=off and not fresh
                a[29]+=churn>0 and not off
                a[30]+=dist==1 and not off
                a[31]+=not off and churn>=2
            for name in (q.keys()|c.keys())-omit:
                new,old=q.get(name),c.get(name)
                a[0]+=1
                if new==old:continue
                s=name.lower()
                typ=1 if (new or old)[0]==b'40000' else 2 if s.endswith(b'.py') else 3 if s.endswith((b'.md',b'.rst',b'.txt')) else 4
                a[typ]+=1
                a[5]+=1
                a[6+int(old is None)+2*int(new is None)]+=1
                a[9]+=b'test' in s
                a[10]+=s.startswith(b'.')
                a[11]+=s.startswith((b'setup',b'pyproject',b'requirements',b'changelog',b'version'))
                a[12]+=s.startswith((b'doc',b'readme',b'example'))
                a[13]+=bool(new and old and new[0]!=old[0])
            a[14]=1;a[15]=bool(a[5])
            items.append([paid,qa,ca,*[cache[rev+':'+d][0] for rev in r['ids'] if rev!=k],*a])
        out.append((i,items))
    return out

def prepare(rows,tag):
    jobs=defaultdict(list)
    for i,r in enumerate(rows):jobs[r['repo']].append((i,r,candidate(r)))
    with ThreadPoolExecutor(8) as pool:
        data=sorted(v for group in pool.map(fetch,jobs.items()) for v in group)
    matrix=np.zeros((len(rows),max(len(g) for _,g in data),50))
    for i,g in data:matrix[i,:len(g)]=g
    np.savez_compressed(R/f'exposure{tag}.npz',data=matrix,digest=[sha(str(r['digests']).encode()) for r in rows])

def acquire(rows,tag,rate,prior):
    z=np.load(R/f'exposure{tag}.npz')
    assert list(z['digest'])==[sha(str(r['digests']).encode()) for r in rows]
    cap=int(rate*UNIT*sum(len(r['context']) for r in rows))
    left=cap;cost=np.zeros(len(rows),int)
    base=np.array([r['base']+r['listing'] for r in rows])
    counts=np.zeros((len(rows),2,44))
    order=np.argsort(-prior,kind='stable')
    columns=z['data'].transpose(1,0,2)
    for i in order:
        for col in columns:
            paid=bool(col[i,0])
            if not (paid or col[i,1]):continue
            reserve=(2-paid)*(2048+LIMIT)
            if min(left,MAX-base[i]-cost[i])<reserve:continue
            q,c=map(int,col[i,1:3])
            price=2048+min(q,LIMIT)+(not paid)*(2048+min(c,LIMIT))
            cost[i]+=price;left-=price
            if q<=LIMIT and (paid or c<=LIMIT): 
                counts[i,int(paid),:16]+=col[i,6:22]
                if not paid:
                    if min(left,MAX-base[i]-cost[i])<3*(2048+LIMIT):continue
                    sizes=col[i,3:6]
                    price=int(np.minimum(sizes,LIMIT).sum()+6144)
                    cost[i]+=price;left-=price
                    if max(sizes)>LIMIT:continue
                counts[i,int(paid),16:]+=col[i,22:]
    assert cost.sum()<=cap and (base+cost<=MAX).all()
    v=counts.sum(1)
    hist=np.sort(v[:,32:38])
    now=np.sort(v[:,38:42])
    scale=np.log1p(hist[:,:3].mean(1))
    excess=np.log1p(v[:,5])-scale
    missing=np.array([len(dirs(r)[0]) for r in rows])-v[:,14]
    return np.c_[missing,np.log1p(hist),np.log1p(now),scale,excess,np.log1p(now[:,1])-np.log1p(now[:,0]),np.log1p(v[:,42:]),np.log1p(v[:,16:32]),np.log1p(v[:,:16]),np.log1p(counts[:,:,:16].reshape(len(rows),-1)),v[:,5]/(1+v[:,0]),(v[:,1:5]>0).sum(1),v[:,5]==0,v[:,5]==1],cost

if __name__=='__main__':
    for i,r in enumerate(known()+[testrows()]):
        prepare(r,i);print(i,len(r),flush=True)
