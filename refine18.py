"""Constrain the influence of high-confidence absent parents on the ordering."""
from model18 import *
from nasab.rank18 import fitpair

def refine(raw,x,y,w,hard,z,k):
    def norm(v):return (v-v[:k].mean())/max(v[:k].std(),1e-8)
    weak=fitpair(x,y,w*(1+np.minimum(.5,(hard-1)/4)),z)
    raw['capped']=weak
    core=norm(raw['pair_uniform'])
    tail=norm(raw['pair_hard'])
    raw['bounded']=core+.25*np.tanh(tail-core)
    raw['blend']=.75*core+.25*tail
    raw['capped_blend']=.5*(core+norm(weak))
    raw['stabilized']=.5*(core+norm(weak))+.2*np.tanh(tail-core)
    return raw

if __name__=='__main__':
    table=[r for i,f in enumerate(folds()) for r in evaluate18(i,*f)]
    write('refined18.csv',table)
    for name in list(dict.fromkeys(r['model'] for r in table))[-5:]:
        r=[z['err35'] for z in table if z['model']==name]
        print(name,np.round(r,4),round(np.mean(r),5))
