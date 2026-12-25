from bench26 import *
PRIMARY26='26_blend'
def freeze_next(create=False):
    freeze26()
    paths=['confirm26.py','results/lock26.json','results/summary26.csv','uncertainty26.py']+[n+'_next26.py' for n in ('extract','gather','data','collect')]
    h={k:sha(Path(k).read_bytes()) for k in paths}
    p=R/'next_lock26.json'
    if create:
        if p.exists():raise FileExistsError(p)
        save(p,h)
    elif h!=load(p):raise ValueError('changed')

def holdout():
    rows=load(R/'confirm26.json')
    sizes=load(R/'sizes23_confirm26.json')
    for r,g in zip(rows,load(R/'catalog24_confirm26.json'),strict=True):
        assert g['check']==sha(str(r['digests']).encode())
        r['catalog']=g
        for t in r['context']:t['sizes']=[sizes[h] for h in t['oids']]
    return order(rows)

def bench():
    freeze_next()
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
        np.savez_compressed(R/f'rep_scores26_{mode}.npz',**out)
        write('rep_summary26.csv',stats);write('rep_events26.csv',traces)
        print(mode,len(r),'done',flush=True)
    focus=[r for r in stats if r['name']==PRIMARY26]
    print('screen',all(h['recall']>=.35 and h['wrong']<=.1*h['issued'] and all(h['error']+.001<t['error'] for t in stats if t['mode']==h['mode'] and t['name']!=PRIMARY26) for h in focus))
if __name__=='__main__':
    with threadpool_limits(1):
        if '--lock' in sys.argv:freeze_next(True)
        else:bench()
