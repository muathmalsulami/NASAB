from train29 import *
from risk29 import frontier,assess
PRIMARY29='29_ensemble'
def freeze29(create=False):
    freeze28()
    names=['results/lock28.json','results/dev29.csv','nasab/anchor29.py','nasab/sync29.py','train29.py','bench29.py','risk29.py','prepare29.py','pins29.json','recover29.py','gather29.py','data29.py','collect29.py']+[f'results/sync29_{i}.npy' for i in range(8)]
    path=R/'lock29.json'
    h={k:sha(Path(k).read_bytes()) for k in names}
    if create:
        if path.exists():raise FileExistsError(path)
        save(path,h)
    elif load(path)!=h:raise ValueError('changed protocol')

def hold29():
    r=load(R/'hold29.json')
    sizes=load(R/'sizes23_hold29.json')
    for t,g in zip(r,load(R/'catalog24_hold29.json'),strict=True):
        assert g['check']==sha(str(t['digests']).encode())
        t['catalog']=g
        for v in t['context']:v['sizes']=[sizes[k] for k in v['oids']]
    return order(r)

class Extended:
    def __init__(self):
        self.rank=fit29()
        x,_,a,b,y,p=design29(FOLDS)
        z=np.c_[x,a,b]
        sizes=[len(panel(i)['good']) for i in FOLDS]
        self.et=tree().fit(z,y)
        self.gb=lgb.train(dict(PARAMS,objective='binary'),lgb.Dataset(z,label=y.astype(int)),num_boost_round=95)
        self.lam=lgb.train(dict(PARAMS,objective='lambdarank',lambdarank_truncation_level=int(.11*np.mean(sizes))),
                            lgb.Dataset(z,label=y.astype(int),group=sizes),num_boost_round=95)
    def scores(self,x,a,b):
        z=np.c_[x,a,b]
        d={'29_'+k:s for k,s in self.rank.scores(x,a,b).items()}
        d.update(sync_gb=self.gb.predict(z,raw_score=True,num_threads=1),
                 sync_lambda=self.lam.predict(z,raw_score=True,num_threads=1),
                 sync_et=self.et.predict_proba(z)[:,1])
        return d

def run29():
    freeze29()
    rows=hold29()
    save(R/'inputs29.json',{k:sha(Path(k).read_bytes()) for k in ['results/hold29.json','results/catalog24_hold29.json','results/sizes23_hold29.json']})
    m=core();ctrl=Controls();extension=Extended()
    prior=fit23(source(21),np.load(CACHE/'old21.npz')['blend'],True)
    d=predictions(m[0],rows)
    d['aux']=read29(rows,Path('../../work/git12'))
    models={k:fit28(k) for k in ['main','half']}
    stats=[];traces=[];decisions=[]
    for mode in MODES28:
        rate=.06 if mode=='half' else .12
        model=models['half' if mode=='half' else 'main']
        r,z=select28(rows,d,mode)
        x,cost,events=signals(*m,r,rate)
        a,b=z['aux'][:,:30],z['aux'][:,30:]
        score=legacy(ctrl,x,a)
        score.update(extension.scores(x,a,b))
        np.testing.assert_allclose(score['29_original'],score['27_motif'],atol=1e-8)
        new=model.scores(x,a)
        score.update({'28_'+k:s for k,s in new.items()})
        score[PRIMARY28]=new[policy(mode)]
        for i,j,k,price,g in events:traces.append(dict(mode=mode,index=i,slot=j,prior=k,price=price))
        out={k:np.c_[s,cost] for k,s in score.items()}
        for n,v,c in compete(m,prior,r,z,rate):
            if n in out:raise ValueError(n)
            if n=='shrink_linear':np.testing.assert_array_equal(cost,c)
            out[n]=np.c_[v[:,0],c]
        assert len(out)==376
        cap=int(rate*UNIT*sum(len(t['context']) for t in r))
        base=np.array([t['base']+t['listing'] for t in r])
        y,p=targets(r);steps=labels(r);split=partition26(r)
        for n,arr in out.items():
            s,c=arr.T
            assert c.sum()<=cap and (base+c<=MAX).all()
            def err(i):return match(y[i],s[i],p[i],.35)['error']
            stats.append(dict(mode=mode,name=n,n=len(y),cap=cap,spent=int(c.sum()),error=err(slice(None)),A=err(split),B=err(~split),band=area(y,s,p),oracle_recall10=frontier(s,y,p)[1]))
        cx,ca,cy,cd,owners,newcal,cuts=calibration(model,mode)
        cs=legacy(ctrl,cx,ca)
        cs.update(extension.scores(cx,ca,np.concatenate([syncdata(i) for i in (4,7)])))
        cs[PRIMARY28]=newcal[policy(mode)]
        for n in [PRIMARY29,'29_anchor','29_direct','27_motif',PRIMARY28,'26_voting','full_gb','sync_lambda','sync_gb','sync_et']:
            safe,_=frontier(cs[n],cy,cd==1)
            for rule,cut in [('target',operating(cs[n],cy,cd==1)),('limited',safe)]:
                use=score[n]>=cut if cut is not None else np.zeros(len(r),bool)
                decisions.append(dict(mode=mode,name=n,rule=rule,cut=cut,**assess(use,y,p,list(map(owner,r))),two=(use&~y&(steps==2)).sum()))
        np.savez_compressed(R/f'scores29_{mode}.npz',**out)
        write('summary29.csv',stats);write('decisions29.csv',decisions);write('events29.csv',traces)
        print(mode,'done',flush=True)
    print('gate',all(t['low']>=.35 and t['high']<=.1 for t in decisions if t['name']==PRIMARY29 and t['rule']=='target')
          and all(v['error']<=.1 and all(v['error']<u['error'] for u in stats if u['mode']==v['mode'] and u['name']!=PRIMARY29) for v in stats if v['name']==PRIMARY29))

if __name__=='__main__':
    with threadpool_limits(1):
        if '--lock' in sys.argv:freeze29(True)
        else:run29()
