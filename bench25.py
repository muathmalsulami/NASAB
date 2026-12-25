from refine25 import *
from bench24 import MODES as LEGACY
PRIMARY='shrink_linear'
TRIALS=MODES+EXTERNAL+['shuffle'+str(j) for j in range(5,10)]
TESTS=('main','half','single')
def freeze(create=False):
    lock24()
    files=['bench25.py','model25.py','refine25.py','nasab/value25.py','collect25.py','gather25.py','extract25.py',
        'data25.py','results/lock24.json','results/repeat_lock24.json','results/pilot25.csv','results/refined25.csv',
        'results/steps25.json','results/sizes23_25.json','results/catalog24_25.json','pins25.json','results/cal25.json']
    d={f:sha(Path(f).read_bytes()) for f in files}
    out=R/'lock25.json'
    if create:
        if out.exists():raise FileExistsError(out)
        save(out,d)
    elif load(out)!=d:raise ValueError('unexpected change')
def parts25():
    rows=load(R/'steps25.json')
    sizes=load(R/'sizes23_25.json')
    for r,g in zip(rows,load(R/'catalog24_25.json'),strict=True):
        assert g['check']==sha(str(r['digests']).encode())
        r['catalog']=g
        for t in r['context']:t['sizes']=[sizes[h] for h in t['oids']]
    ns=sorted(set(map(owner,rows)),key=lambda n:sha(('25/'+n).encode()))
    reserve=set(ns[::4])
    return [order([r for r in rows if (owner(r) in reserve)==b]) for b in (True,False)]

def subset(rows,d,mode):
    if mode!='single':return rows,d
    ix=[i for i,r in enumerate(rows) if int(sha(('one25/'+r['commit']).encode())[:8],16)%4==r['steps']-1]
    assert len(ix)*4==len(rows)
    return [rows[i] for i in ix],{k:v[ix] for k,v in d.items()}

def compare(rows,preds,mode):
    y=labels(rows)
    methods=list(preds)
    owners,ix=np.unique(list(map(owner,rows)),return_inverse=True)
    vals=np.array([loss(preds[k][:,:3],y) for k in methods])
    vals=np.vstack([vals,np.mean([v for k,v in zip(methods,vals) if k.startswith('shrink_shuffle')],0)])
    methods.append('shuffle_mean')
    sums=np.stack([np.bincount(ix,weights=v) for v in vals],1)
    per=sums/np.bincount(ix)[:,None]
    diff=per-per[:,[methods.index(PRIMARY)]]
    draws=np.random.default_rng(25).multinomial(len(owners),np.ones(len(owners))/len(owners),10000)
    sim=draws@diff/len(owners)
    avg=diff.mean(0)
    rad=np.quantile(abs(sim-avg).max(axis=1),.95)
    return [dict(mode=mode,model=k,macro=per[:,i].mean(),pooled=vals[i].mean(),gain=avg[i],wins=sum(diff[:,i]>0),
            lower=avg[i]-rad,upper=avg[i]+rad,lo=np.quantile(sim[:,i],.025),hi=np.quantile(sim[:,i],.975))
            for i,k in enumerate(methods)]

def run25():
    freeze()
    engine=load_engine();model=fitting();value=train_value();meta=train_meta(model,value)
    prior=fit23(source(21),np.load(CACHE/'old21.npz')['blend'],True)
    cal,c=parts25()
    print('cases',len(cal),len(c),len(set(map(owner,c))),flush=True)
    zz,xx=predictions(engine,cal),predictions(engine,c)
    stats=[];events=[];paired=[]
    for mode in TESTS:
        rate=.06 if mode=='half' else .12
        a,z=subset(cal,zz,mode);b,x=subset(c,xx,mode)
        def policies25(r,d):
            yield from revised(meta,model,value,r,d['blend'],rate,TRIALS)
            for n,p,cost,log in policies(model,r,d['blend'],rate,METHOD24):
                if n!='base':yield '24_'+n,p,cost,log
            for n,p,cost,log,_ in runpolicies(r,d,prior,engine,rate,LEGACY):yield n,p,cost,log
        cg=np.array([candidate(r)==r['truth'] for r in a])
        good=np.array([candidate(r)==r['truth'] for r in b])
        y,t=labels(a),labels(b)
        out={}
        cap=int(rate*UNIT*sum(len(r['context']) for r in b))
        for left,right in zip(policies25(a,z),policies25(b,x),strict=True):
            n,p,cost,log=right
            if n in out or n!=left[0] or sum(cost)>cap:raise ValueError(n)
            prob=calibrator(left[1],y)(p)
            f=LogisticRegression().fit(left[1][y==1],cg[y==1]) if len(set(cg[y==1]))==2 else None
            pc=prob[:,0]*(f.predict_proba(p)[:,1] if f is not None else cg[y==1].mean())
            issue=5*(1-pc)<prob[:,0]
            stats.append(dict(mode=mode,n=len(t),model=n,**evaluate(b,prob,good),cap=cap,spent=sum(cost),paid=sum(cost>0),
                         issued=sum(issue),wrong=sum(issue&~good),recall=sum(issue&good)/sum(t==1)))
            out[n]=np.c_[prob,cost,pc]
            if n.startswith('shrink_'):
                events.extend(dict(mode=mode,model=n,index=i,slot=j,prior=k,price=v,expected=g) for i,j,k,v,g in log)
        paired.extend(compare(b,out,mode))
        np.savez_compressed(R/f'prob25_{mode}.npz',**out)
        print(mode,len(out),sorted((r['macro'],r['model']) for r in paired if r['mode']==mode)[:3],flush=True)
    write('summary25.csv',stats);write('paired25.csv',paired);write('events25.csv',events)
    ok=all(r['gain']>.001 and r['lower']>0 for r in paired if r['mode']=='main' and r['model']!=PRIMARY)
    for mode in TESTS:
        h=next(r for r in stats if r['mode']==mode and r['model']==PRIMARY)
        ok=ok and h['recall']>=.35 and h['wrong']<=.1*h['issued'] and all(h['band']<r['band'] for r in stats if r['mode']==mode and r['model']!=PRIMARY)
    print('gate',ok)
if __name__=='__main__':
    with threadpool_limits(1):
        if '--lock' in sys.argv:
            save(R/'cal25.json',parts25()[0]);freeze(True)
        else:run25()

