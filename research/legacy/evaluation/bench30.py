from train30 import *
PRIMARY30='30_mix'

def freeze30(create=False):
    freeze29()
    names=['results/lock29.json','results/dev30.csv','nasab/fragment30.py','size30.py','train30.py','prepare30.py','bench30.py']
    names += [n+'30'+suffix+'.py' for suffix in ('','b') for n in ('recover','collect','data','gather')]
    names += [f'results/frag30_{i}.npy' for i in range(8)]
    names += [f'results/bytes30_{mode}_{i}.npy' for i in range(8) for mode in ('main','half')]
    path=R/'lock30.json'
    h={k:sha(Path(k).read_bytes()) for k in names}
    if create:
        if path.exists():raise FileExistsError(path)
        save(path,h)
    elif load(path)!=h:raise ValueError('changed protocol')

def hold30(tag='30'):
    r=load(R/f'hold{tag}.json')
    sizes=load(R/f'sizes23_hold{tag}.json')
    for t,g in zip(r,load(R/f'catalog24_hold{tag}.json'),strict=True):
        assert g['check']==sha(str(t['digests']).encode())
        t['catalog']=g
        for v in t['context']:v['sizes']=[sizes[k] for k in v['oids']]
    return order(r)

class NewControls:
    def __init__(self):
        self.f=Fragment().fit()
        x,a,b,f,t,y,d=material(FOLDS,'main')
        z=np.c_[x,a,b,f,t]
        sizes=[len(panel(i)['good']) for i in FOLDS]
        self.et=tree().fit(z,y)
        self.lam=lgb.train(dict(PARAMS,objective='lambdarank',lambdarank_truncation_level=int(.11*np.mean(sizes))),
                            lgb.Dataset(z,label=y.astype(int),group=sizes),num_boost_round=95)
    def scores(self,x,a,b,f,t):
        z=np.c_[x,a,b,f,t]
        out={'30_'+k:v for k,v in self.f.scores(x,a,b,f,t).items()}
        out.update(frag_et=self.et.predict_proba(z)[:,1],frag_lambda=self.lam.predict(z,raw_score=True,num_threads=1))
        return out
def run30(tag):
    freeze30()
    rows=hold30(tag);extra=NewControls()
    save(R/f'inputs{tag}.json',{k:sha(Path(k).read_bytes()) for k in [f'pins{tag}.json',f'results/hold{tag}.json',f'results/catalog24_hold{tag}.json',f'results/sizes23_hold{tag}.json']})
    m=core();ctrl=Controls();extension=Extended()
    prior=fit23(source(21),np.load(CACHE/'old21.npz')['blend'],True)
    d=predictions(m[0],rows)
    d['aux']=read30(rows,Path('../../work/git12'),True)
    models={k:fit28(k) for k in ['main','half']}
    stats=[];traces=[];decisions=[]
    for mode in MODES28:
        rate=.06 if mode=='half' else .12
        model=models['half' if mode=='half' else 'main']
        r,z=select28(rows,d,mode)
        x,cost,events=signals(*m,r,rate)
        a,b,f=z['aux'][:,:30],z['aux'][:,30:80],z['aux'][:,80:]
        score=legacy(ctrl,x,a)
        score.update(extra.scores(x,a,b,f,sizes(r,events)))
        np.testing.assert_allclose(score['30_base'],score['27_motif'],atol=1e-8)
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
        assert len(out)==386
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
        cs.update(extra.scores(*material([4,7],'half' if rate==.06 else 'main')[:5]))
        for n in [PRIMARY30,'30_all','30_gb','30_correction','30_scope','frag_et','frag_lambda',PRIMARY29,'29_anchor','29_direct','27_motif',PRIMARY28,'26_voting','full_gb','sync_lambda','sync_gb','sync_et']:
            safe,_=frontier(cs[n],cy,cd==1)
            for rule,cut in [('target',operating(cs[n],cy,cd==1)),('limited',safe)]:
                use=score[n]>=cut if cut is not None else np.zeros(len(r),bool)
                decisions.append(dict(mode=mode,name=n,rule=rule,cut=cut,**assess(use,y,p,list(map(owner,r))),two=(use&~y&(steps==2)).sum()))
        np.savez_compressed(R/f'scores{tag}_{mode}.npz',**out)
        write(f'summary{tag}.csv',stats);write(f'decisions{tag}.csv',decisions);write(f'events{tag}.csv',traces)
        print(mode,'done',flush=True)
    print('gate',all(t['low']>=.35 and t['high']<=.1 for t in decisions if t['name']==PRIMARY30 and t['rule']=='target')
          and all(v['error']<=.1 and all(v['error']<u['error'] for u in stats if u['mode']==v['mode'] and u['name']!=PRIMARY30) for v in stats if v['name']==PRIMARY30))

if __name__=='__main__':
    with threadpool_limits(1):
        if '--lock' in sys.argv:freeze30(True)
        else:run30('30b' if '--rep' in sys.argv else '30')
