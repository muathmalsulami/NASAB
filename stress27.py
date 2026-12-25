"""One blinded panel per edit, only direct source vs nearest gap. Reallocate support budget."""
from bench27 import *
def nearest(rows):
    out=[r for r in rows if int(sha(('adjacent27/'+r['commit']).encode())[:8],16)%2==r['steps']-1]
    assert len({r['commit'] for r in out})==len(out)==len(rows)//4
    return out

def stress():
    freeze27()
    r=nearest(testrows())
    aux=raw(r,Path('../../work/git12'))
    m=core()
    ranker=Controls()
    prior=fit23(source(21),np.load(CACHE/'old21.npz')['blend'],True)
    d=predictions(m[0],r)
    s,cost,events=ranker.score(m,r,aux,.12)
    out={k:np.c_[v,cost] for k,v in s.items()}
    for n,v,c in compete(m,prior,r,d,.12):
        if n in out:raise ValueError(n)
        if n=='shrink_linear':np.testing.assert_array_equal(c,cost)
        out[n]=np.c_[v[:,0],c]
    assert len(out)==357
    y,p=targets(r)
    cap=int(.12*UNIT*sum(len(t['context']) for t in r))
    base=np.array([t['base']+t['listing'] for t in r])
    stats=[]
    for k,arr in out.items():
        z,c=arr.T
        assert (c+base<=MAX).all() and c.sum()<=cap
        stats.append(dict(mode='nearest',name=k,n=len(y),cap=cap,spent=int(c.sum()),
                    error=match(y,z,p,.35)['error'],band=area(y,z,p)))
    np.savez_compressed(R/'scores27_nearest.npz',**out)
    write('stress27.csv',stats)
    write('stress_events27.csv',[dict(mode='nearest',index=i,slot=j,prior=k,price=b) for i,j,k,b,g in events])
    print('nearest',len(r),p.sum())
if __name__=='__main__':
    with threadpool_limits(1):stress()
