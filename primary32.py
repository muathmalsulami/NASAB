from rivals32 import *
from signal26 import design,inputs,evidence,NAMES,logit

def primary(engine,rows):
    base=engine.stage(design(rows),0)
    p=base['blend']
    cases,_=inputs(rows,p)
    t=logit(np.hstack([p]+[base[k] for k in NAMES]).clip(.0001,.9999))
    v=np.stack([evidence(r,c,{})[:-53] for r,c in zip(rows,cases,strict=True)])
    return np.c_[t,v]

if __name__=='__main__':
    with threadpool_limits(1):
        engine=load_engine()
        r=known()[0][:100]
        x=panel(0)['main'][:100]
        np.testing.assert_allclose(primary(engine,r),np.c_[x[:,12:15],x[:,24:150]],atol=1e-7)
        for tag in ['32','32b']:
            rows=hold30(tag)
            prepare(rows,tag)
            x=np.c_[primary(engine,rows),read31(rows,ROOT,True)]
            np.save(R/f'primary{tag}.npy',x)
            print(tag,x.shape,flush=True)
