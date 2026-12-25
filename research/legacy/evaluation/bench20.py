from data20 import folds,masked,owner
from bench19 import LOCK as PREVIOUS,predict19,fit18,refine,predict17,policies,Path,load,sha,json,sys,report
from refine20 import improve,train_heads,mix,labels,np,candidate,logit,write,calibrate,match,area,roc_auc_score
from collections import defaultdict
PRIMARY='unpaired'
LOCK=PREVIOUS+['results/lock19.json','PLAN20.md','bench20.py','infer20.py','data20.py','model20.py','refine20.py',
 'nasab/cohesion20.py','broker20.py','extract20.py','gather20.py','list20.txt','pins20.json','prepare20.py',
 'results/fresh20.json','results/inventory20.json','results/pilot20.csv','results/refined20.csv']+[
 'results/'+n+'_links20.json' for n in ('prior17','fresh17','fresh18','fresh19','fresh20')]

def lock(make=False):
    hashes={f:sha(Path(f).read_bytes()) for f in LOCK}
    if make:
        with open('results/lock20.json','x') as f:json.dump(hashes,f,indent=2)
    elif hashes!=load('results/lock20.json'):raise ValueError('inputs changed')

def raw_models(a,b,rows,tag):
    ids=list(map(candidate,rows))
    if tag=='new':
        h=train_heads(a,b,rows)
        out=mix(b,h)
        improve(b,h,out)
        out['unpaired_no_links']=mix(b,{k:v for k,v in h.items() if k.startswith('base')})['unpaired']
        out['unpaired_no_specialist']=mix(b,{k:v for k,v in h.items() if 'near' not in k})['unpaired']
        out['prior']=np.zeros(len(rows))
        for name,s in out.items():yield name,s,-s
    elif tag=='old':
        idx=np.array([r['ids'].index(key) for r,key in zip(rows,ids)])
        for name,p in refine(predict17(a,b,rows)).items():
            s=p[np.arange(len(rows)),idx]
            yield 'old_'+name,logit(np.clip(p[:,4],1e-7,1-1e-7)),s
    elif tag in ('band','special_band','rank'):
        if tag=='rank':keys,m,_=fit18(a,b,rows)
        else:
            if tag=='special_band':
                a=[r for r in a if r['near']]
                b=[r for r in b if r['near']]
            keys,m=predict19(a,b,rows)
        assert keys==ids
        for name,(s,_,_) in m.items():yield tag+'_'+name,-s,s
    elif tag=='legacy':
        # Policies report their old decisions internally; supply dummy evaluation targets to the adapter.
        fake=[dict(r,repo='blind',truth=('a' if j%2==0 else None)) for j,r in enumerate(rows)]
        for v,_,chosen,_,s in policies(a,b,fake):
            if v['cost']!=5 or s is None or v['model'].startswith('single_'):continue
            assert list(chosen)==ids
            yield 'legacy_'+v['model'],-np.log1p(s),s
    else:raise ValueError(tag)

def evaluate(i,tag):
    a,b,cal,c=folds(True)[i]
    print(i,tag,[len(g) for g in (a,b,cal,c)],flush=True)
    ids=list(map(candidate,c))
    good,present=labels(c,ids)
    k=len(cal)
    probs=[];scores=[];costs=[];projects=[]
    scopes={'all':np.ones(len(c),bool)}
    for key in ('near','strict','querynear','double','side'):
        scopes[key]=np.array([bool(r[key]) and r['near'] for r in c])
    for name,abslog,s in raw_models(a,b,masked(cal+c),tag):
        pa,pc=calibrate((abslog,s),cal)
        s=s[k:]
        if not (np.all(np.isfinite(s)) and np.all(pc+pa<=1+1e-9)):raise ValueError(name)
        for j,r in enumerate(c):
            probs.append(dict(model=name,index=j,candidate=ids[j],score=s[j],absent=pa[j],correct=pc[j],charge=r['total']))
        for scope,mask in scopes.items():
            g,p,y,q=good[mask],present[mask],pa[mask],s[mask]
            if not len(g):continue
            f=~p
            v=area(g,q,p)
            scores.append(dict(fold=i,model=name,scope=scope,n=len(g),brier=np.mean((y-f)**2),auc=roc_auc_score(f,y),
                nll=-np.log(np.clip(np.where(f,y,1-y),1e-12,1)).mean(),band=v,
                **{'e'+str(j):(match(g,q,p,j/100) or {}).get('error','') for j in (20,35,50)}))
        mask=scopes['near']
        cases=[r for r,keep in zip(c,mask) if keep]
        for cost in (2,5,10):
            stats=report(cases,np.array(ids)[mask],(cost*(1-pc)<1-pa)[mask],cost)[0]
            costs.append(dict(fold=i,model=name,cost=cost,**stats))
        by=defaultdict(list)
        for r,v in zip(cases,((~present[mask])-pa[mask])**2):by[owner(r)].append(v)
        projects.extend(dict(model=name,owner=o,n=len(values),total=sum(values)) for o,values in sorted(by.items()))
    for mode,table in [('scores',scores),('probs',probs),('costs',costs),('projects',projects)]:
        write(tag+'_'+mode+str(i)+'_20.csv',table)
    print('done',i,tag,len(by),len(probs)//len(c),flush=True)
if __name__=='__main__':
    if '--lock' in sys.argv:lock(True)
    else:
        lock()
        if sys.argv[1]=='all':
            import concurrent.futures as cf
            with cf.ProcessPoolExecutor(5) as pool:
                jobs=[pool.submit(evaluate,i,t) for t in ['legacy','new','old','band','special_band','rank'] for i in range(3)]
                for job in jobs:job.result()
        else:evaluate(int(sys.argv[2]),sys.argv[1])

