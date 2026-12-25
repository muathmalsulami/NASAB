from run23 import *
from collect24 import path
from nasab.probe24 import Predictor,build,observe
from nasab.probe24 import buy as pick
from concurrent.futures import ThreadPoolExecutor
METHODS=['uniform','static','dynamic','stop','active','stable','cheap','cover','entropy','random']

def dataset(v):
    rows=load(path(v))
    catalog=load(R/f'catalog{v}_24.json')
    for r,meta in zip(rows,catalog,strict=True):
        assert meta['check']==sha(str(r['digests']).encode())
        r['catalog']=meta
    if v=='24':
        sizes=load(R/'sizes23_pins24.json')
        for r in rows:
            for t in r['context']:t['sizes']=[sizes[h] for h in t['oids']]
    return order(rows)
def inputs(rows,p):
    cases=[build(r,a) for r,a in zip(rows,p,strict=True)]
    ranks=[np.asarray(r['pairs'])[:,:,[0,1,2,4]].sum((0,2)).argsort(kind='stable') for r in rows]
    def read(i,j):
        t=rows[i]['catalog']['items'][j]
        return observe(cases[i].probes[j],ranks[i],t['match']),t['price']
    return cases,read
def fitting():
    rows=dataset('21')+dataset('22')
    raw=np.vstack([np.load(CACHE/f'old{v}.npz')['blend'] for v in (21,22)])
    return Predictor().fit(*inputs(rows,raw),labels(rows))
def budget(cases,rate):
    return int(rate*UNIT*sum(c.slots for c in cases))

def policies(model,rows,p,rate,methods=METHODS):
    cases,reader=inputs(rows,p)
    limit=budget(cases,rate)
    for method in ['none']+methods:
        if method=='none':
            reads=[{} for _ in rows];cost=np.zeros(len(rows),int);events=[]
        else:
            reads,cost,events=pick(cases,reader,method,limit,int(method[7:]) if method.startswith('shuffle') else 24)
        assert sum(cost)<=limit
        for head,raw in model.predict(cases,reads).items():
            yield head+'_'+method,raw,cost,events
    yield 'base',p,np.zeros(len(rows),int),[]

def development():
    engine=load_engine()
    model=fitting()
    cal=dataset('23');dev=dataset('r')
    def compute(rows):
        return engine.stage(design(rows),0)['blend']
    z,p=compute(cal),compute(dev)
    np.savez(CACHE/'dev24.npz',cal=z,dev=p)
    joblib.dump(model,CACHE/'model24.bin')
    y=labels(dev);t=labels(cal);scores=[]
    for a,b in zip(policies(model,cal,z,.12),policies(model,dev,p,.12),strict=True):
        n,u,c,e=b
        prob=calibrator(a[1],t)(u)
        scores.append(dict(model=n,rps=loss(prob,y).mean(),brier=np.mean((prob[:,0]-(y==1))**2),spent=sum(c),reads=len(e)))
    scores.sort(key=lambda s:s['rps'])
    print(scores[:3],flush=True);write('pilot24.csv',scores)
if __name__=='__main__':
    with threadpool_limits(1):development()
