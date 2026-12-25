"""Disjoint training, calibration and new evaluation groups. One result per method per fold."""
from bench17 import LOCK as OLD,anonymous,refine,predict17,policies,scores,report,write
from data18 import folds,owner
from model18 import fit18
from metrics17 import match,labels
from fetch09 import Path,sha,load,sys,json
import numpy as np
LOCK=OLD+['results/lock17.json','PLAN18.md','bench18.py','infer18.py','data18.py','nasab/rank18.py','model18.py',
          'refine18.py','gather18.py','list18.txt','extract18.py','pins18.json','results/inventory18.json',
          'results/pilot18.csv','results/refined18.csv','results/fresh18.json']

def lock(make=False):
    h={s:sha(Path(s).read_bytes()) for s in LOCK}
    if make:
        with open('results/lock18.json','x') as f:json.dump(h,f,indent=2)
    elif h!=load('results/lock18.json'):raise ValueError('inputs changed')

def measure(i,tag):
    a,b,c=folds(True)[i]
    print(tag,i,[(len(g),len(set(map(owner,g)))) for g in (a,b,c)],flush=True)
    records=[];decisions=[];raw=[]
    def add(name,ids,score,cost,accepted):
        stats=report(c,ids,accepted,cost)[0]
        decisions.append(dict(fold=i,model=name,cost=cost,**stats))
        if cost==5 and score is not None:
            correct,present=labels(c,ids)
            for j,r in enumerate(c):
                records.append(dict(fold=i,model=name,index=j,pred=ids[j],score=score[j],
                         correct=int(correct[j]),accepted=int(accepted[j]),charge=r['total']))
    if tag=='legacy':
        for v,_,ids,accept,s in policies(a,b,c):
            add('legacy_'+v['model'],ids,s,v['cost'],accept)
    else:
        blind=[anonymous(r) for r in c]
        if tag=='posterior':
            for name,p in refine(predict17(a,b,blind)).items():
                ids,good=scores(c,p)
                for cost in (2,5,10):add(name,ids,good,cost,cost*(1-good)<1-p[:,4])
        elif tag=='rank':
            keys,m,oof=fit18(a,b,blind)
            ids=[r['ids'][ord(x)-97] for r,x in zip(c,keys)]
            for name,(s,good,pres) in m.items():
                name='rank_'+name
                for cost in (2,5,10):add(name,ids,s,cost,cost*(1-good)<pres)
                for j,r in enumerate(c):
                    raw.append(dict(model=name,fold=i,index=j,repo=r['repo'],commit=r['commit'],truth=r['truth'] or '',
                        pred=ids[j],score=s[j],correct_prob=good[j],absent=1-pres[j]))
            write('rank_probs'+str(i)+'_18.csv',raw)
            write('mining'+str(i)+'_18.csv',[dict(index=j,repo=r['repo'],missing=int(r['truth'] is None),
                    oof=oof[j],weight=1+6*(r['truth'] is None)*oof[j]**2) for j,r in enumerate(a)])
        else:raise ValueError(tag)
    for mode,rows in [('records',records),('decisions',decisions)]:
        write(tag+'_'+mode+str(i)+'_18.csv',rows)
    print('done',tag,i,len(records)//len(c),flush=True)

if __name__=='__main__':
    if '--lock' in sys.argv:lock(True)
    else:
        lock()
        if sys.argv[1]=='all':
            import concurrent.futures as cf
            with cf.ProcessPoolExecutor(3) as pool:
                jobs=[pool.submit(measure,i,tag) for tag in ['legacy','posterior','rank'] for i in range(3)]
                for job in jobs:job.result()
        else:measure(int(sys.argv[2]),sys.argv[1])
