from train23 import *
from data23 import source,partition
from nasab.sequential23 import Learner,File,Panel,schedule,UNIT,MAX
from nasab.steps22 import acquire
import csv,json
RATES=[.06,.12,.24]
STRATEGIES=['mixed','safe','aggressive','static','first','no_stop','direct','variance','information','entropy','boundary','cheap','coverage','random']
STRATEGIES+=['absolute','balanced','rare','uncosted','conditional','absolute@stop','balanced@stop','conditional@stop','boundary@stop']
STRATEGIES+=['delta','uniform_price','conditional@fixed','conditional@one','delta@fixed','delta@one','uniform_price@fixed','uniform_price@one']+['rnd_'+str(i) for i in range(24,35)]
BUNDLES=['entropy','boundary','random','value','hybrid','uncertain','cheap','spread','separate']

def panel(r,p):
    rank=np.asarray(r['pairs'])[:,:,[0,1,2,4]].sum((0,2)).argsort(kind='stable')
    fs=[]
    for t in r['context']:
        ids=[t['oids'][k] for k in rank]
        fs.append(File(tuple(ids.index(v) for v in ids),tuple(t['sizes'][k] for k in rank)))
    return Panel(r['base']+r['listing'],tuple(p),tuple(fs)),rank
def make(rows,p):
    pairs=[panel(r,u) for r,u in zip(rows,p,strict=True)]
    def fetch(i,j):
        t=rows[i]['context'][j]
        return np.asarray(t['evidence'])[pairs[i][1]],t['bytes']
    return [v for v,_ in pairs],fetch
def fit23(rows,p,anchored=False):
    a,fetch=make(rows,p)
    values=[[fetch(i,j)[0] for j in range(len(v.files))] for i,v in enumerate(a)]
    return Learner(anchored).fit(a,values,labels(rows),list(map(owner,rows)))

def runpolicies(rows,d,m,engine,rate,names):
    panels,fetch=make(rows,d['blend'])
    limit=int(UNIT*sum(len(v.files) for v in panels)*rate)
    base=np.array([v.base for v in panels])
    assert max(base)<=MAX
    yield 'base',np.array(d['blend']),np.zeros(len(rows),int),[],limit
    for name in names:
        raw,cost,events=schedule(m,panels,fetch,name,limit)
        yield name,raw,cost,events,limit
    for name in BUNDLES:
        _,cost,files,_=buy(rows,d['x'],d['blend'],engine.gate,name,rate)
        got=cost>0
        for h in ['blend','average','hist','boost','ordinal','extra','forest','linear']:
            yield '22_'+h+'_'+name,np.where(got[:,None],d['full_'+h],d[h]),cost,[],limit
        # Identical updater to sequential policies, purchasing entire bundles.
        pp=np.array(d['blend'])
        for i in files:
            pp[i]=m.predict(panels[i],{j:fetch(i,j)[0] for j in range(len(panels[i].files))})
        yield 'pack_'+name,pp,cost,[],limit

def split(rows,d):
    cal,test=partition(rows)
    ids={id(r):j for j,r in enumerate(rows)}
    return [(g,{k:v[[ids[id(r)] for r in g]] for k,v in d.items()}) for g in (cal,test)]

def load_engine():
    return joblib.load(CACHE/'engine.bin')

def predictions(engine,rows):
    x=design(rows)
    return dict(x=x,**engine.stage(x,0),**{'full_'+n:v for n,v in engine.stage(np.c_[x,np.stack(list(map(extra,rows)))],1).items()})

def correctness(z,cal,p,prob):
    present=labels(cal)==1
    y=np.array([candidate(r)==r['truth'] for r in cal])[present]
    if len(set(y))==1:return prob[:,0]*y.mean()
    f=LogisticRegression(C=1).fit(z[present],y)
    return prob[:,0]*f.predict_proba(p)[:,1]

def run(final=False,anchored=True):
    if final:
        from freeze23 import check
        check()
    engine=load_engine()
    train=source(21)
    model=fit23(train,np.load(CACHE/'old21.npz')['blend'],anchored)
    rows=source(23 if final else 22)
    d=predictions(engine,rows) if final else dict(np.load(CACHE/'old22.npz'))
    (cal,z),(test,x)=split(rows,d)
    print('panels',len(cal),len(test),len(set(map(owner,test))),flush=True)
    k=list(map(candidate,test))
    good=np.array([v==r['truth'] for v,r in zip(k,test)])

    scores=[];stored={};actions=[]
    for rate in (RATES if final else [.12]):
        for a,b in zip(runpolicies(cal,z,model,engine,rate,STRATEGIES),runpolicies(test,x,model,engine,rate,STRATEGIES),strict=True):
            name,p,cost,log,limit=b
            assert name==a[0] and sum(cost)<=limit
            prob=calibrator(a[1],labels(cal))(p)
            pc=correctness(a[1],cal,p,prob)
            issue=5*(1-pc)<prob[:,0]
            n2=sum(k==1 for i,j,k,v,w in log) if log else sum(len(r['context'])==2 and u>0 for r,u in zip(test,cost))
            scores.append(dict(rate=rate,model=name,**evaluate(test,prob,good),issued=sum(issue),wrong=sum(issue&~good),
                  recall=sum(issue&good)/sum(labels(test)==1),spent=sum(cost),limit=limit,first=sum(cost>0),second=n2))
            if final:
                stored[name]=np.c_[prob,cost,pc]
                actions.extend(dict(rate=rate,model=name,index=i,file=j,prior=k,charge=v,priority=w) for i,j,k,v,w in log)
        if final:np.savez_compressed(R/f'probs23_{int(100*rate)}.npz',**stored)
        print(rate,sorted((round(s['rps'],6),s['model']) for s in scores if s['rate']==rate)[:6],flush=True)
    if final:write('events23.csv',actions)
    write('summary23.csv' if final else 'selection23.csv',sorted(scores,key=lambda r:(r['rate'],r['rps'])))
if __name__=='__main__':
    with threadpool_limits(1):run('--test' in sys.argv)
