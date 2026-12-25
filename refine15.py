"""Separate identification from open-set rejection. Design-only comparisons."""
from pilot15 import *
from nasab.multi13 import fit_scores
from nasab.evolve14 import fit

def conditional(scores,y,w):
    present=y!=4
    def f(t):
        u=scores[:len(y)][present]/np.exp(t)
        return np.average(logsumexp(u,axis=1)-u[np.arange(len(u)),y[present]],weights=w[present])
    opt=minimize_scalar(f,bounds=(-8,12),method='bounded')
    return softmax(scores[len(y):]/np.exp(opt.x),axis=1)

def split_head(a,b,c):
    rows=b+c
    k=len(b)
    y=target(b)
    w=weights(b)
    L=logs([r['distances'] for r in rows],learn(a))
    end,one,two=L
    # Log evidence for a single edit versus two, integrated over all orders.
    known=logsumexp(end+one,axis=1)
    hidden=logsumexp(end+two,axis=1)
    contrast=np.clip(known-hidden,-10,10)
    entropy=lambda score:-np.sum(softmax(score,axis=1)*np.log(np.maximum(softmax(score,axis=1),1.e-60)),axis=1)
    generative=[contrast,entropy(end),entropy(end+one),np.log1p(-known)]
    raw=np.asarray([r['pairs'] for r in rows])[:,:,:,[0,1,2,4]].sum(axis=(1,3))
    choice=conditional(end+one,y,w)
    simple=conditional(-raw,y,w)
    signals=[]
    for mode in ['sites','context','both']:
        _,_,p=(fit if mode=='both' else fit_scores)(a,rows,mode)
        for name in ['extra','boost','pool']:
            # Predict present versus absent separately from wrong rank.
            v=p[name][:,2]
            signals.append(logit(np.clip(v,.001,.999)))
            if mode=='sites' and name=='boost':
                yield 'sites_conditional',np.column_stack([simple*(1-v[k:,None]),v[k:]])
    def calibrated(X):
        mat=np.column_stack(X)
        model=make_pipeline(StandardScaler(),LogisticRegression(C=.15,max_iter=1000))
        model.fit(mat[:k],y==4,logisticregression__sample_weight=w)
        return model.predict_proba(mat[k:])[:,1]
    for name,X,post in [('separate',signals,simple),('order_only',signals,choice),
                 ('likelihood_only',signals+generative,simple),('latent_bridge',signals+generative,choice),
                 ('evidence_only',generative,choice)]:
        v=calibrated(X)
        yield name,np.column_stack([post*(1-v[:,None]),v])
if __name__=='__main__':
    a,b,c=datasets()
    out=[]
    for m,p in split_head(a,b,c):
        r=evaluate(c,p)[0]
        out.append(dict(method=m,**r))
        print(m,*(round(float(r[k]),5) for k in ['nll','brier','absent_brier','loss','issued','wrong','recall']))
    write('refine15.csv',out)
