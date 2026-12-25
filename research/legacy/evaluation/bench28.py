from train28 import *
from stress27 import nearest
PRIMARY28='28_policy'
MODES28=('main','half','single','nearest')
def freeze28(create=False):
    freeze27()
    names=['results/lock27b.json','results/inputs27.json','results/dev28.csv','nasab/budget28.py','train28.py','bench28.py','prepare28.py','pins28.json','recover28.py','gather28.py','data28.py','collect28.py']+[f'results/data28_{i}.npz' for i in range(8)]
    path=R/'lock28.json'
    h={k:sha(Path(k).read_bytes()) for k in names}
    if create:
        if path.exists():raise FileExistsError(path)
        save(path,h)
    elif load(path)!=h:raise ValueError('changed protocol')

def hold28():
    r=load(R/'hold28.json')
    sizes=load(R/'sizes23_hold28.json')
    for t,g in zip(r,load(R/'catalog24_hold28.json'),strict=True):
        assert g['check']==sha(str(t['digests']).encode())
        t['catalog']=g
        for v in t['context']:v['sizes']=[sizes[k] for k in v['oids']]
    return order(r)

def select28(rows,d,mode):
    if mode!='nearest':return subset(rows,d,mode)
    kept=nearest(rows)
    yes={id(t) for t in kept}
    ix=[j for j,t in enumerate(rows) if id(t) in yes]
    return kept,{k:v[ix] for k,v in d.items()}

def policy(mode):return 'rich' if mode=='half' else 'matched'

def calibration(model,mode):
    cols=['half' if mode=='half' else 'main','aux','good','depth','owner']
    x,a,y,d,owners=[np.concatenate([panel(i)[k] for i in (4,7)]) for k in cols]
    scores=model.scores(x,a)
    cuts={name:calibrated_cut(z,y,d==1,owners) for name,z in scores.items()}
    return x,a,y,d,owners,scores,cuts

def run():
    freeze28()
    rows=hold28();print(len(rows),len(set(map(owner,rows))),flush=True)
    save(R/'inputs28.json',{k:sha(Path(k).read_bytes()) for k in ['results/hold28.json','results/catalog24_hold28.json','results/sizes23_hold28.json']})
    m=core();ctrl=Controls()
    prior=fit23(source(21),np.load(CACHE/'old21.npz')['blend'],True)
    d=predictions(m[0],rows)
    d['aux']=raw(rows,Path('../../work/git12'))
    models={k:fit28(k) for k in ['main','half']}
    stats=[];traces=[];decisions=[]
    for mode in MODES28:
        rate=.06 if mode=='half' else .12
        model=models['half' if mode=='half' else 'main']
        r,z=select28(rows,d,mode)
        x,cost,events=signals(*m,r,rate)
        a=z['aux']
        score=legacy(ctrl,x,a)
        new=model.scores(x,a)
        score.update({'28_'+k:s for k,s in new.items()})
        score[PRIMARY28]=new[policy(mode)]
        if mode!='half':np.testing.assert_allclose(score[PRIMARY28],score['27_motif'],atol=1.e-8)
        for i,j,k,b,g in events:traces.append(dict(mode=mode,index=i,slot=j,prior=k,price=b))
        out={k:np.c_[s,cost] for k,s in score.items()}
        for n,v,c in compete(m,prior,r,z,rate):
            if n in out:raise ValueError(n)
            if n=='shrink_linear':np.testing.assert_array_equal(cost,c)
            out[n]=np.c_[v[:,0],c]
        assert len(out)==367
        cap=int(rate*UNIT*sum(len(t['context']) for t in r))
        base=np.array([t['base']+t['listing'] for t in r])
        y,p=targets(r);steps=labels(r);split=partition26(r)
        for n,arr in out.items():
            s,c=arr.T
            assert c.sum()<=cap and (base+c<=MAX).all()
            def err(i):return match(y[i],s[i],p[i],.35)['error']
            stats.append(dict(mode=mode,name=n,n=len(y),cap=cap,spent=int(c.sum()),error=err(slice(None)),A=err(split),B=err(~split),band=area(y,s,p)))
        cx,ca,cy,cd,owners,newcal,cuts=calibration(model,mode)
        oldcal=legacy(ctrl,cx,ca)
        for n in [PRIMARY28,'27_motif','26_lr','26_voting','full_gb','full_et','28_rich','28_matched']:
            cs=newcal[policy(mode)] if n==PRIMARY28 else newcal[n[3:]] if n.startswith('28_') else oldcal[n]
            for rule,cut in [('original',operating(cs[:376],cy[:376],cd[:376]==1)),('expanded',operating(cs,cy,cd==1)),('cluster',calibrated_cut(cs,cy,cd==1,owners))]:
                use=score[n]>=cut;fp=use&~y
                decisions.append(dict(mode=mode,name=n,rule=rule,cut=cut,issued=use.sum(),wrong=fp.sum(),recall=(use&y).sum()/p.sum(),fdr=fp.sum()/max(1,use.sum()),two=(fp&(steps==2)).sum()))
        np.savez_compressed(R/f'scores28_{mode}.npz',**out)
        write('summary28.csv',stats);write('decisions28.csv',decisions);write('events28.csv',traces)
        print(mode,'done',flush=True)
    print('operating gate',all(t['recall']>=.35 and t['fdr']<=.1 for t in decisions if t['name']==PRIMARY28 and t['rule']=='cluster'))

def legacy(self,x,a):
        scores={'26_'+n:v for n,v in self.lr.scores(x).items()}
        scores.update({'27_'+n:v for n,v in self.new.scores(x,a).items()})
        for k,model in self.trees.items():
            z=x if k.startswith('basic') else np.c_[x,a]
            scores[k]=model.predict_proba(z)[:,1] if k.endswith('_et') else model.predict(z,raw_score=True,num_threads=1)
        return scores

if __name__=='__main__':
    with threadpool_limits(1):
        if '--lock' in sys.argv:freeze28(True)
        else:run()
