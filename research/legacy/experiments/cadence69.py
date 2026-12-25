from concurrent.futures import ThreadPoolExecutor
import numpy as np,json,subprocess
from cases12 import sha,Path
R=Path('results')
def counts(job):
    name,cases=job
    p=Path('../../work/git12')/sha(name.encode())[:16]
    raw=subprocess.check_output(['git','-C',str(p),'rev-list','--parents',(p/'pinned').read_text().strip()])
    g={q:v[0] for q,*v in (line.split() for line in raw.decode().splitlines()) if v}
    res=[]
    for i,ids in cases:
        gaps=[]
        for u,v in zip(ids,ids[1:]):
            count=0
            while u!=v:
                u=g[u];count+=1
            gaps.append(count)
        assert min(gaps)>0
        res.append((i,gaps))
    return res
def train():
    tasks=[];i=0
    for line in open(R/'large52.jsonl'):
        name,data=json.loads(line)
        cases=[(i+j,ids[:6]) for j,(_,_,ids) in enumerate(data)]
        if cases:tasks.append((name,cases))
        i+=len(data)
    with ThreadPoolExecutor(6) as pool:
        result=sorted(v for seq in pool.map(counts,tasks) for v in seq)
    assert len(result)==50202 and all(i==j for j,(i,x) in enumerate(result))
    a=np.array([x for _,x in result])
    np.save(R/'cadence69.npy',a)
    print('cadence',np.unique(a[:,0],return_counts=True),np.mean(a==1,0),np.mean(a,0),flush=True)
def diagnose():
    from policy64 import VALID,panel,groups40
    from dev40 import rows36,defaultdict
    d=panel(VALID)[3]
    g,_=groups40(VALID)
    score=np.load(R/'dev65.npz')
    s=score['base']+.5*score['out'].mean(0)[0,1]
    cut=np.sort(s[panel(VALID)[2]])[-1403]
    r=sum((rows36(t) for t in VALID),[])
    jobs=defaultdict(list)
    for j in g[:,1]:
        v=r[j]
        jobs[v['repo']].append((j,[v['commit']]+v['ordered'][:5]))
    with ThreadPoolExecutor(5) as pool:
        out=sorted(item for w in pool.map(counts,jobs.items()) for item in w)
    for flag in (False,True):
        a=np.array([x for j,x in out if (s[j]>=cut)==flag])
        print(flag,len(a),np.mean(a==1,0),np.mean(a,0))
if __name__=='__main__':train();diagnose()

