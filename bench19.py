"""Pre-specified proposals. Every score must concern exactly the supplied candidate."""
from bench18 import LOCK as OLD,policies,refine,predict17,fit18,report,Path,sys,json,sha,load
from model19 import *
from refine19 import improve
from rival19 import add_rivals

LOCK=OLD+['rival19.py','results/rival19.csv','results/lock18.json','PLAN19.md','bench19.py','infer19.py','gather19.py','list19.txt','pins19.json',
 'data19.py','extract19.py','results/fresh19.json','results/inventory19.json','model19.py','refine19.py',
 'results/pilot19.csv','results/refined19.csv','nasab/band19.py']

def lock(make=False):
    h={s:sha(Path(s).read_bytes()) for s in LOCK}
    if make:
        with open('results/lock19.json','x') as f:json.dump(h,f,indent=2)
    elif h!=load('results/lock19.json'):raise ValueError('lock changed')

def predict19(a,b,c):
    raw,z,ids,y,present=score19(a,b,c)
    improve(raw,z,y,present,b)
    add_rivals(raw,z,a,b,c)
    return ids[len(b):],dict(calibrate(raw,y,present,len(b)))

def run(i,tag):
    a,b,c=folds(True)[i]
    ids=list(map(candidate,c))
    good,present=labels(c,ids)
    anon=list(map(anonymous,c))
    index=np.array([r['ids'].index(v) for v,r in zip(ids,c)])
    print(i,tag,len(c),len(set(map(owner,c))),sum(good),flush=True)
    records=[];dec=[];stats=[];probs=[]
    def add(name,s,cost,accepted):
        dec.append(dict(fold=i,model=name,cost=cost,**report(c,ids,accepted,cost)[0]))
        if cost!=5 or s is None:return
        v=area(good,s,present)
        if v is None:raise ValueError('infeasible')
        stats.append(dict(fold=i,model=name,area=v,**{'e'+str(j):match(good,s,present,j/100)['error'] for j in range(20,51,5)}))
        for j,r in enumerate(c):
            records.append(dict(model=name,index=j,candidate=ids[j],score=s[j],correct=int(good[j]),
                                accepted=int(accepted[j]),charge=r['total']))
    if tag=='legacy':
        for row,_,proposals,accepted,s in policies(a,b,c):
            if row['model'].startswith('single_'):continue
            if list(proposals)!=ids:raise ValueError(row['model'])
            add('legacy_'+row['model'],s,row['cost'],accepted)
    elif tag=='old':
        for name,p in refine(predict17(a,b,anon)).items():
            s=p[np.arange(len(c)),index]
            for cost in (2,5,10):add(name,s,cost,cost*(1-s)<1-p[:,4])
    else:
        if tag=='new':keys,m=predict19(a,b,anon)
        else:keys,m,_=fit18(a,b,anon)
        assert keys==[r['ids'][j] for r,j in zip(anon,index)]
        for name,(s,p,v) in m.items():
            if tag=='rank':name='rank_'+name
            for cost in (2,5,10):add(name,s,cost,cost*(1-p)<v)
            if tag=='new':
                probs.extend(dict(model=name,index=j,repo=r['repo'],commit=r['commit'],truth=r['truth'] or '',
                    candidate=ids[j],score=s[j],prob_correct=p[j],prob_absent=1-v[j],cost5=int(5*(1-p[j])<v[j]))
                    for j,r in enumerate(c))
        if probs:write('pred'+str(i)+'_19.csv',probs)
    for k,data in [('records',records),('decisions',dec),('scores',stats)]:write(tag+'_'+k+str(i)+'_19.csv',data)
    print('done',i,tag,len(stats),flush=True)

if __name__=='__main__':
    if '--lock' in sys.argv:lock(True)
    else:
        lock()
        if sys.argv[1]=='all':
            import concurrent.futures as cf
            with cf.ProcessPoolExecutor(4) as pool:
                jobs=[pool.submit(run,i,tag) for tag in ['legacy','new','old','rank'] for i in range(3)]
                for job in jobs:job.result()
        else:run(int(sys.argv[2]),sys.argv[1])
