from train26 import *
from confirm25 import freeze as prior_lock
from sklearn.linear_model import LogisticRegression
PRIMARY26='26_lr'
MODES26=('main','half','single')
def freeze26(create=False):
    prior_lock()
    files=['bench26.py','train26.py','signal26.py','nasab/precision26.py','nasab/band19.py','nasab/rank18.py','metrics17.py','results/dev26.csv','replica26.json','results/replica_lock25.json','results/repeat26.json','results/catalog24_repeat26.json','results/sizes23_repeat26.json','results/repeat25.json','results/catalog24_repeat25.json','results/sizes23_repeat25.json']+[n+'26.py' for n in ('extract','gather','data','collect')]+[f'results/learn26_{j}.npz' for j in range(5)]
    h={n:sha(Path(n).read_bytes()) for n in files}
    p=R/'lock26.json'
    if create:
        if p.exists():raise FileExistsError(p)
        save(p,h)
    elif h!=load(p):raise ValueError('inputs changed')

def holdout():
    rows=load(R/'repeat26.json')
    sizes=load(R/'sizes23_repeat26.json')
    for r,g in zip(rows,load(R/'catalog24_repeat26.json'),strict=True):
        assert g['check']==sha(str(r['digests']).encode())
        r['catalog']=g
        for t in r['context']:t['sizes']=[sizes[h] for h in t['oids']]
    return order(rows)

def partition26(rows):
    owners=sorted(set(map(owner,rows)),key=lambda k:sha(('split26/'+k).encode()))
    a=set(owners[::2])
    return np.array([owner(r) in a for r in rows])

def operating(s,y,p):
    top=int(np.ceil(.35*p.sum()))
    if y.sum()<top:raise ValueError('recall infeasible')
    return np.sort(s[y])[-top]

def score26(m,ranker,rows,rate):
    x,c,e=signals(*m,rows,rate)
    return {'26_'+k:s for k,s in ranker.scores(x).items()},c,e

def compete(m,prior,r,d,rate):
    engine,model,value,meta=m
    for n,v,c,_ in revised(meta,model,value,r,d['blend'],rate,TRIALS):
        yield n,v,c
    for n,v,c,_ in policies(model,r,d['blend'],rate,METHOD24):
        if n!='base':yield '24_'+n,v,c
    for n,v,c,_,_ in runpolicies(r,d,prior,engine,rate,LEGACY):yield n,v,c

def bench():
    freeze26()
    m=core();ranker=train(historical())
    prior=fit23(source(21),np.load(CACHE/'old21.npz')['blend'],True)
    cal=load(R/'cal25.json');rows=holdout()
    d=predictions(m[0],rows)
    stats=[];traces=[]
    for mode in MODES26:
        rate=.06 if mode=='half' else .12
        r,x=subset(rows,d,mode)
        a=subset(cal,{},mode)[0]
        score,cost,ev=score26(m,ranker,r,rate)
        sc,_,_=score26(m,ranker,a,rate)
        out={k:np.c_[s,cost] for k,s in score.items()}
        for i,j,k,b,g in ev:traces.append(dict(mode=mode,index=i,slot=j,prior=k,price=b))
        for n,v,c in compete(m,prior,r,x,rate):
            if n in out:raise ValueError(n)
            if n=='shrink_linear':
                np.testing.assert_array_equal(cost,c)
                np.testing.assert_allclose(score['26_previous'],logit(v[:,0].clip(.0001,.9999)))
            out[n]=np.c_[v[:,0],c]
        assert len(out)==340
        cap=int(rate*UNIT*sum(len(t['context']) for t in r))
        base=np.array([t['base']+t['listing'] for t in r])
        y,p=targets(r)
        split=partition26(r)
        for n,arr in out.items():
            s,c=arr.T
            assert c.sum()<=cap and (base+c<=MAX).all()
            def err(i):return match(y[i],s[i],p[i],.35)['error']
            row=dict(mode=mode,name=n,n=len(y),cap=cap,spent=int(c.sum()),error=err(slice(None)),A=err(split),B=err(~split),band=area(y,s,p),cut='',recall='',issued='',wrong='')
            if n in sc:
                cut=operating(sc[n],*targets(a))
                use=s>=cut
                row.update(cut=cut,recall=sum(y&use)/sum(p),issued=sum(use),wrong=sum(use&~y))
            stats.append(row)
        np.savez_compressed(R/f'scores26_{mode}.npz',**out)
        write('summary26.csv',stats);write('events26.csv',traces)
        print(mode,len(r),'done',flush=True)
    focus=[r for r in stats if r['name']==PRIMARY26]
    print('screen',all(h['recall']>=.35 and h['wrong']<=.1*h['issued'] and all(h['error']+.001<t['error'] for t in stats if t['mode']==h['mode'] and t['name']!=PRIMARY26) for h in focus))
if __name__=='__main__':
    with threadpool_limits(1):
        if '--lock' in sys.argv:freeze26(True)
        else:bench()
