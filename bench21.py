from bench20 import LOCK as OLD,raw_models,labels,np,candidate,write,calibrate,match,area,roc_auc_score,report,Path,load,sha,json,sys,defaultdict
from data21 import cohorts,masked,owner
from route21 import predict
PRIMARY='affine0.01'
LOCK=OLD+['results/lock20.json','PLAN21.md','bench21.py','infer21.py','data21.py','nasab/router21.py','nasab/refined21.py','route21.py','extract21.py','gather21.py','expand21.py','pins21.json','extra21.json','results/fresh21.json','results/fresh21_links20.json','results/inventory21.json','results/refined21.csv','results/pilot21.csv']

def methods(i,tag,a,b,t,rows):
    if tag!='route':
        yield from raw_models(a,b,rows,tag)
        return
    out,w=predict(a,b,t,rows)
    write(f'weights{i}_21.csv',[{key:val[j] for key,val in w.items()} for j in range(len(rows))])
    for key,s in out.items():
        if not key.startswith('orig_'):yield key,s,-s

def lock(make=False):
    hashes={f:sha(Path(f).read_bytes()) for f in LOCK}
    if make:
        with open('results/lock21.json','x') as f:json.dump(hashes,f,indent=2)
    elif hashes!=load('results/lock21.json'):raise ValueError('inputs changed')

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
    a,b,t,cal,c=cohorts(True)[i]
    print(i,tag,[len(g) for g in (a,b,cal,c)],flush=True)
    ids=list(map(candidate,c))
    good,present=labels(c,ids)
    k=len(cal)
    probs=[];scores=[];costs=[];projects=[]
    scopes={'all':np.ones(len(c),bool)}
    scopes['far']=np.array([not r['near'] for r in c])
    for key in ('near','strict','querynear','double','side'):
        scopes[key]=np.array([bool(r[key]) for r in c])
    for name,abslog,s in methods(i,tag,a,b,t,masked(cal+c)):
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
        mask=scopes['all']
        cases=[r for r,keep in zip(c,mask) if keep]
        for cost in (2,5,10):
            stats=report(cases,np.array(ids)[mask],(cost*(1-pc)<1-pa)[mask],cost)[0]
            costs.append(dict(fold=i,model=name,cost=cost,**stats))
        by=defaultdict(list)
        for r,v in zip(cases,((~present[mask])-pa[mask])**2):by[owner(r)].append(v)
        projects.extend(dict(model=name,owner=o,n=len(values),total=sum(values)) for o,values in sorted(by.items()))
    for mode,table in [('scores',scores),('probs',probs),('costs',costs),('projects',projects)]:
        write(tag+'_'+mode+str(i)+'_21.csv',table)
    print('done',i,tag,len(by),len(probs)//len(c),flush=True)
if __name__=='__main__':
    if '--lock' in sys.argv:lock(True)
    else:
        lock()
        if sys.argv[1]=='all':
            import concurrent.futures as cf
            with cf.ProcessPoolExecutor(6) as pool:
                jobs=[pool.submit(evaluate,i,t) for t in ['route','legacy','new','old','band','special_band','rank'] for i in range(3)]
                for job in jobs:job.result()
        else:evaluate(int(sys.argv[2]),sys.argv[1])

