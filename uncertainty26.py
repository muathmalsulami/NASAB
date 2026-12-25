from bench26 import *
import confirm26

def bootstrap(y,p,s,ids,draws):
    idx=np.argsort(-s,kind='stable')
    end=np.r_[np.flatnonzero(np.diff(s[idx])),len(s)-1]
    out=[]
    for sample in np.array_split(draws,50):
        w=sample[:,ids[idx]]
        target=.35*(w@p[idx])
        tp=np.cumsum(w*y[idx],axis=1)[:,end]
        fp=np.cumsum(w*(~y[idx]),axis=1)[:,end]
        assert (tp[:,-1]>=target).all() and min(target)>0
        i=np.arange(len(w));k=np.argmax(tp>=target[:,None],axis=1)
        low=np.where(k,tp[i,k-1],0);base=np.where(k,fp[i,k-1],0)
        wrong=base+(target-low)*(fp[i,k]-base)/(tp[i,k]-low)
        out.extend(wrong/(target+wrong))
    return np.asarray(out)

def report(rep):
    prefix='rep_' if rep else ''
    module=confirm26 if rep else sys.modules['bench26']
    primary=module.PRIMARY26
    rows=module.holdout()
    out=[]
    for mode in MODES26:
        r=subset(rows,{},mode)[0]
        y,p=targets(r)
        g,ids=np.unique(list(map(owner,r)),return_inverse=True)
        draws=np.random.default_rng(26).multinomial(len(g),np.ones(len(g))/len(g),5000)
        with np.load(R/f'{prefix}scores26_{mode}.npz') as d:
            scores={k:d[k][:,0] for k in d.files}
        err={k:match(y,s,p,.35)['error'] for k,s in scores.items()}
        best=min((k for k in scores if not k.startswith('26_')),key=err.get)
        controls=['shrink_linear','26_lr','26_target','26_blend','26_lambda','22_hist_spread','post_raw','pack_value','22_ordinal_random']
        keys=list(dict.fromkeys([primary,*controls,best]))
        dist=np.stack([bootstrap(y,p,scores[k],ids,draws) for k in keys])
        delta=dist-dist[0]
        diff=np.array([err[k]-err[primary] for k in keys])
        rad=np.quantile(abs(delta-diff[:,None]).max(0),.95)
        for j,k in enumerate(keys):
            lo,hi=np.quantile(delta[j],[.025,.975])
            out.append(dict(mode=mode,name=k,owners=len(g),primary=primary,best_legacy=best,
                    error=err[k],gain=diff[j],low=lo,high=hi,sim_low=diff[j]-rad,sim_high=diff[j]+rad))
    write(prefix+'uncertainty26.csv',out)
if __name__=='__main__':
    report('--rep' in sys.argv)
