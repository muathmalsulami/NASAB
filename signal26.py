from confirm25 import *
from bench25 import parts25 as first
from nasab.multi13 import features as reference
from nasab.probe24 import features as probe_features
from model22 import NAMES

def evidence(r,c,reads):
    i=reference(r,'mean')[0]
    a=np.asarray(r['pairs'])
    d=a[:,:,[0,1,2,4]].sum(2)
    order=d.sum(0).argsort(kind='stable')
    rivals=[k for k in order if k!=i]
    # Project the edit onto each direction from candidate toward a rival.
    g=np.array(r['distances'],float)
    ref=g[i+1,np.array(rivals)+1]
    v=g[0,i+1];w=g[0,np.array(rivals)+1]
    proj=(v+ref-w)/np.maximum(1,2*ref)
    rel=np.log((v+1)/(ref+1))
    x=np.c_[proj.min(1),proj.max(1),rel.min(1),rel.max(1),(ref>0).sum(1)]
    deltas=d[:,rivals]-d[:,i,None]
    b=a[:,i,:]
    details=np.r_[x[0],x.mean(0),np.max(x,0),np.sort(deltas.min(1)),
        np.sort(deltas[:,0]),np.sum(deltas<0),np.min(deltas.sum(0)),
        np.min(b,0),np.max(b,0),np.abs(b[0]-b[1]),np.log1p(v.sum()),np.log1p(v.min()),
        np.asarray(r['links'])[:22],np.asarray(r['past'])]
    return np.r_[details,probe_features(c,reads)]

def signals(engine,model,value,meta,rows,rate,external=None):
    base=engine.stage(design(rows),0)
    p=base['blend']
    cases,reader=inputs(rows,p)
    if external is not None:reader=external
    reads,cost,events,post=query(cases,reader,value,budget(cases,rate),'linear')
    heads=model.predict(cases,reads)
    u=evaluate_heads(meta,p,post,heads)
    probs=[u['shrink'],u['joint'],u['fusion'],post,p,heads['lr'],heads['gb'],heads['et']]+[base[k] for k in NAMES]
    z=logit(np.hstack(probs).clip(.0001,.9999))
    details=np.stack([evidence(r,c,g) for r,c,g in zip(rows,cases,reads,strict=True)])
    return np.c_[z,details],cost,events

def core():
    model=fitting();value=train_value()
    return load_engine(),model,value,train_meta(model,value)

def previous():
    return [dataset('24'),repeat(),first()[1],parts25()[1]]

def targets(rows):
    return np.array([candidate(r)==r['truth'] for r in rows]),labels(rows)==1

if __name__=='__main__':
    with threadpool_limits(1):
        m=core()
        for j,r in enumerate(previous()+[first()[0]]):
            x,c,e=signals(*m,r,.12)
            print(j,x.shape,c.sum(),flush=True)
            np.savez_compressed(R/f'learn26_{j}.npz',x=x,c=c,y=targets(r))
