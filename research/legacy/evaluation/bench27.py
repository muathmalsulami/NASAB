from train27 import *
from nasab.rank18 import tree,lgb,PARAMS
PRIMARY27='27_motif'
def freeze27(create=False):
    freeze_next()
    files=['results/next_lock26.json','results/dev27.csv','nasab/near27.py','nasab/motif27.py',
           'bench27.py','train27.py','prepare27.py','gather27.py','extract27.py','collect27.py','data27.py',
           'results/learn27_5.npz','results/learn27_6.npz','pins27.txt','results/lock27.json','stress27.py']+[f'results/aux27_{i}.npz' for i in range(7)]
    d={k:sha(Path(k).read_bytes()) for k in files}
    p=R/'lock27b.json'
    if create:
        if p.exists():raise FileExistsError(p)
        save(p,d)
    elif d!=load(p):raise ValueError('changed')
def testrows():
    rows=load(R/'hold27.json')
    sizes=load(R/'sizes23_hold27.json')
    for r,g in zip(rows,load(R/'catalog24_hold27.json'),strict=True):
        assert g['check']==sha(str(r['digests']).encode())
        r['catalog']=g
        for t in r['context']:t['sizes']=[sizes[h] for h in t['oids']]
    return order(rows)

class Controls:
    def __init__(self):
        self.lr=train(historical())
        self.new=fitting27()
        x,a,y,d,g=[np.concatenate(q) for q in zip(*(data27(j) for j in FOLDS))]
        groups=[len(data27(i)[0]) for i in FOLDS]
        self.trees={}
        for name,z in [('basic',x),('full',np.c_[x,a])]:
            self.trees[name+'_et']=tree().fit(z,y)
            for tag,params in [('gb',dict(objective='binary')),('lambda',dict(objective='lambdarank',lambdarank_truncation_level=int(.11*np.mean(groups))))]:
                ds=lgb.Dataset(z,label=y.astype(int),group=groups if tag=='lambda' else None)
                self.trees[name+'_'+tag]=lgb.train(dict(PARAMS,**params),ds,num_boost_round=95)
    def score(self,m,r,a,rate):
        x,c,e=signals(*m,r,rate)
        scores={'26_'+n:v for n,v in self.lr.scores(x).items()}
        scores.update({'27_'+n:v for n,v in self.new.scores(x,a).items()})
        for k,model in self.trees.items():
            z=x if k.startswith('basic') else np.c_[x,a]
            scores[k]=model.predict_proba(z)[:,1] if k.endswith('_et') else model.predict(z,raw_score=True,num_threads=1)
        return scores,c,e

def bench():
    freeze27()
    m=core();ranker=Controls()
    prior=fit23(source(21),np.load(CACHE/'old21.npz')['blend'],True)
    cal=load(R/'cal25.json');rows=testrows()
    aux=raw(rows,Path('../../work/git12'))
    save(R/'inputs27.json',{k:sha(Path(k).read_bytes()) for k in ['pins27.json','results/hold27.json','results/catalog24_hold27.json','results/sizes23_hold27.json']})
    d=predictions(m[0],rows)
    stats=[];traces=[]
    for mode in MODES26:
        rate=.06 if mode=='half' else .12
        r,x=subset(rows,d,mode)
        a=subset(cal,{},mode)[0]
        score,cost,ev=ranker.score(m,r,subset(rows,{'a':aux},mode)[1]['a'],rate)
        sc,_,_=ranker.score(m,a,subset(cal,{'a':data27(4)[1]},mode)[1]['a'],rate)
        out={k:np.c_[s,cost] for k,s in score.items()}
        for i,j,k,b,g in ev:traces.append(dict(mode=mode,index=i,slot=j,prior=k,price=b))
        for n,v,c in compete(m,prior,r,x,rate):
            if n in out:raise ValueError(n)
            if n=='shrink_linear':
                np.testing.assert_array_equal(cost,c)
                np.testing.assert_allclose(score['26_previous'],logit(v[:,0].clip(.0001,.9999)))
            out[n]=np.c_[v[:,0],c]
        assert len(out)==357
        cap=int(rate*UNIT*sum(len(t['context']) for t in r))
        base=np.array([t['base']+t['listing'] for t in r])
        y,p=targets(r)
        split=partition26(r)
        for n,arr in out.items():
            s,c=arr.T
            assert c.sum()<=cap and (base+c<=MAX).all()
            def err(i):return match(y[i],s[i],p[i],.35)['error']
            row=dict(mode=mode,name=n,n=len(y),cap=cap,spent=int(c.sum()),error=err(slice(None)),A=err(split),B=err(~split),band=area(y,s,p),near=match(y,s,p,.35,labels(r)<=2)["error"],cut='',recall='',issued='',wrong='')
            if n in sc:
                cut=operating(sc[n],*targets(a))
                use=s>=cut
                row.update(cut=cut,recall=sum(y&use)/sum(p),issued=sum(use),wrong=sum(use&~y))
            stats.append(row)
        np.savez_compressed(R/f'scores27_{mode}.npz',**out)
        write('summary27.csv',stats);write('events27.csv',traces)
        print(mode,len(r),'done',flush=True)
    focus=[r for r in stats if r['name']==PRIMARY27]
    print('screen',all(h['recall']>=.35 and h['wrong']<=.1*h['issued'] and all(h['error']+.001<t['error'] for t in stats if t['mode']==h['mode'] and t['name']!=PRIMARY27) for h in focus))
if __name__=='__main__':
    with threadpool_limits(1):
        if '--lock' in sys.argv:freeze27(True)
        else:bench()
