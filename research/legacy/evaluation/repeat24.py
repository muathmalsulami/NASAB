from experiment24 import *
from freeze23 import check as prev_check
from collections import defaultdict
PRIMARY='lr_static'
MAIN=.12
METHOD24=METHODS+['fixed','early','deep','wide']+['shuffle'+str(i) for i in range(10)]
MODES=['conditional','boundary@stop','conditional@fixed','conditional@one','entropy','cheap','random','boundary']
def lock24(create=False):
    prev_check()
    files=['bench24.py','experiment24.py','collect24.py','data24.py','nasab/probe24.py','gather24.py','extract24.py',
      'pins24.json','results/steps24.json','results/lock23.json','results/pilot24.csv','results/sizes23_pins24.json',
      'results/cal24.json']+[f'results/catalog{v}_24.json' for v in ('21','22','23','r','24')]
    d={k:sha(Path(k).read_bytes()) for k in files}
    dest=R/'lock24.json'
    if create:
        if dest.exists():raise RuntimeError('locked')
        save(dest,d)
    elif d!=load(dest):raise ValueError('pipeline drift')

def repeat():
    rows=load(R/'check24.json')
    sizes=load(R/'sizes23_check24.json')
    for r,t in zip(rows,load(R/'repeat24_24.json'),strict=True):
        assert sha(str(r['digests']).encode())==t['check']
        r['catalog']=t
        for v in r['context']:v['sizes']=[sizes[h] for h in v['oids']]
    return order(rows)

def cohorts():
    return load(R/'cal24.json'),repeat()

def frozen():
    return {n:sha(Path(n).read_bytes()) for n in ['repeat24.py','results/lock24.json','results/summary24.csv',
            'gather_more24.py','extract_more24.py','verifycatalog24.py','verifydata24.py']}

def analyze(rows,results,rate):
    y=labels(rows)
    names,ix=np.unique(list(map(owner,rows)),return_inverse=True)
    draws=np.random.default_rng(24).multinomial(len(names),np.ones(len(names))/len(names),10000)
    vals={k:loss(v[:,:3],y) for k,v in results.items()}
    vals['mean_random']=np.mean([u for k,u in vals.items() if k.startswith('mix_shuffle')],axis=0)
    grads=np.stack([u-vals[PRIMARY] for u in vals.values()])
    means=grads.mean(axis=1)
    deltas=np.stack([np.bincount(ix,weights=v) for v in grads],axis=1)
    sim=draws@deltas/(draws@np.bincount(ix))[:,None]
    radius=np.quantile(abs(sim-means).max(axis=1),.95)
    return [dict(rate=rate,model=n,rps=vals[n].mean(),gain=means[j],lower=np.quantile(sim[:,j],.025),
            upper=np.quantile(sim[:,j],.975),low=means[j]-radius,high=means[j]+radius,wins=sum(deltas[:,j]>0))
            for j,n in enumerate(vals) if n!=PRIMARY]

def run24():
    lock24()
    assert frozen()==load(R/"repeat_lock24.json")
    engine=load_engine()
    model=fitting()
    model23=fit23(source(21),np.load(CACHE/'old21.npz')['blend'],True)
    cal,test=cohorts()
    print('cases',len(cal),len(test),len(set(map(owner,test))),flush=True)
    z=predictions(engine,cal);x=predictions(engine,test)
    y=labels(cal);t=labels(test)
    cg=np.array([candidate(r)==r['truth'] for r in cal]);good=np.array([candidate(r)==r['truth'] for r in test])
    stats=[];paired=[];audit=[]
    for rate in (MAIN,):
        def simulate(data,d):
            for name,p,c,e in policies(model,data,d['blend'],rate,METHOD24):
                if name!='base':yield name,p,c,e
            for name,s,c,e,_ in runpolicies(data,d,model23,engine,rate,MODES):yield name,s,c,e
        out={}
        cap=int(UNIT*rate*sum(len(r['context']) for r in test))
        for a,b in zip(simulate(cal,z),simulate(test,x),strict=True):
            n,p,c,e=b
            assert n==a[0] and sum(c)<=cap and n not in out
            prob=calibrator(a[1],y)(p)
            f=LogisticRegression().fit(a[1][y==1],cg[y==1])
            pc=prob[:,0]*f.predict_proba(p)[:,1]
            issue=5*(1-pc)<prob[:,0]
            stats.append(dict(rate=rate,model=n,**evaluate(test,prob,good),spent=sum(c),limit=cap,paid=sum(c>0),
                issued=sum(issue),wrong=sum(issue&~good),recall=sum(issue&good)/sum(t==1)))
            out[n]=np.c_[prob,c,pc]
            if n.startswith('mix_'):
                audit.extend(dict(rate=rate,model=n,index=i,slot=j,prior=k,price=v) for i,j,k,v in e)
        np.savez_compressed(R/f'checkprobs24_{round(100*rate)}.npz',**out)
        paired.extend(analyze(test,out,rate))
        print(rate,sorted((r['rps'],r['model']) for r in stats if r['rate']==rate)[:4],flush=True)
    write('repeat24.csv',sorted(stats,key=lambda r:(r['rate'],r['rps'])))
    write('checkpaired24.csv',paired)
    write('checkevents24.csv',audit)
    h=next(r for r in stats if r['model']==PRIMARY and r['rate']==MAIN)
    ok=all(r['gain']>.001 and r['low']>0 for r in paired if r['rate']==MAIN)
    ok=ok and h['recall']>=.35 and h['wrong']<=.1*h['issued'] and all(h['band']<r['band'] for r in stats if r['rate']==MAIN and r['model']!=PRIMARY)
    print('gate',ok,h)
if __name__=='__main__':
    if '--lock' in sys.argv:
        file=R/'repeat_lock24.json'
        if file.exists():raise FileExistsError(file)
        save(file,frozen())
    else:
        with threadpool_limits(1):run24()
