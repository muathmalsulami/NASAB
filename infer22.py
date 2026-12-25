"""Primary endpoint and simultaneous 95% owner-block bootstrap."""
from bench22 import *
import csv,itertools
PRIMARY='blend_entropy'

def read(file):
    with open(R/(file+'22.csv')) as f:return list(csv.DictReader(f))
def run():
    lock()
    c=order(parts(True)[-1]);y=labels(c)
    owners,idx=np.unique([owner(r) for r in c],return_inverse=True)
    names=[];totals=[];groups=[];byclass=[]
    target=None
    for n,g in itertools.groupby(read('probs'),lambda r:r['model']):
        g=list(g);names.append(n)
        p=np.array([[float(r[k]) for k in ('p1','p12','p123')] for r in g])
        assert len(p)==len(c) and np.all(pmf(p)>=-1e-9)
        losses=loss(p,y)
        totals.append(np.bincount(idx,weights=losses))
        med=1+(p<.5).sum(1)
        top=1+pmf(p).argmax(1)
        for j in range(1,5):
            sel=y==j
            byclass.append(dict(model=n,depth=j,n=sum(sel),rps=losses[sel].mean(),accuracy=np.mean(top[sel]==j),
                          mae=np.mean(abs(med[sel]-j)),estimated=(4-p[sel].sum(1)).mean(),
                          **{'top'+str(k):sum(top[sel]==k) for k in range(1,5)}))
        if n==PRIMARY:
            target=p
            for label,mask in [('side',[bool(r['side']) for r in c]),('no_support',[not r['context'] for r in c]),
                               ('with_support',[bool(r['context']) for r in c])]:
                groups.append(dict(group=label,n=sum(mask),rps=losses[mask].mean(),mae=np.mean(abs(med[mask]-y[mask]))))
    write('depth22.csv',byclass);write('slices22.csv',groups)
    m=names.index(PRIMARY)
    raw=np.stack(totals,axis=1)
    gain=(raw-raw[:,[m]]).sum(0)/len(c)
    draw=np.random.default_rng(22).multinomial(len(owners),np.ones(len(owners))/len(owners),10000)
    sim=(draw@(raw-raw[:,[m]]))/(draw@np.bincount(idx))[:,None]
    radius=np.quantile(np.max(abs(sim-gain),axis=1),.95)
    write('paired22.csv',[dict(model=n,gain=gain[i],lower=np.quantile(sim[:,i],.025),upper=np.quantile(sim[:,i],.975),
          simultaneous_low=gain[i]-radius,simultaneous_high=gain[i]+radius) for i,n in enumerate(names) if i!=m])
    scores=read('summary')
    row=next(r for r in scores if r['model']==PRIMARY)
    ok=min(gain[i] for i,n in enumerate(names) if i!=m and not n.startswith('tempered_'))>max(.001,radius)
    ok=ok and all(float(row['band'])<float(r['band']) for r in scores+read('previous') if r['model']!=PRIMARY and not r['model'].startswith('tempered_'))
    ok=ok and float(row['recall'])>=.35 and float(row['wrong'])<=.1*float(row['issued'])
    print('pass',ok,'radius',radius,'methods',len(names),'repos',len(owners))
if __name__=='__main__':run()

