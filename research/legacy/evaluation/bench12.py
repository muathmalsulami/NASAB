from fetch09 import Path,sha,sys,save,load
from nasab.risk12 import rank,decision
from collections import Counter
import csv,json,math,random
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier,HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

R=Path('results')
LOCK=['PLAN12.md','bench12.py','nasab/risk12.py','cases12.py','git12.py','prepare12.py','deps12.json',
      'pins12.json','results/cases12.json','results/data12.json']
COSTS=(2,5,10)

def write(f,rows):
    with (R/f).open('w',newline='',encoding='utf8') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def make(d):
    rows=d['rows']
    split=np.array([d['groups'][r['repo']] for r in rows])
    names=np.array([r['repo'] for r in rows])
    counts=Counter(names)
    weights=np.array([1/counts[n] for n in names])
    return rows,split,names,weights

def matrix(rows,rule):
    pairs=[rank(r['scores'],r['graph'],rule) for r in rows]
    x=np.array([z for i,z in pairs])
    ids=[r['ids'][i] for r,(i,_) in zip(rows,pairs)]
    y=np.array([2 if r['truth'] is None else int(r['truth']!=k) for r,k in zip(rows,ids)])
    return x,y,ids

def meta(x,p):
    # Probability pooling plus localized edit count, spread, gap and isolation.
    return np.column_stack((np.log(np.clip(p,.002,1)),x[:,[3,6,13,14,17,-3]]))

def train(x,y,split,w):
    fit=split=='fit'
    cal=split=='cal'
    probs={}
    for name,model in [('logistic',make_pipeline(StandardScaler(),LogisticRegression(C=.15,max_iter=2000))),
                       ('extra',ExtraTreesClassifier(n_estimators=300,min_samples_leaf=4,random_state=12,n_jobs=1)),
                       ('boost',HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=7,min_samples_leaf=14,
                                learning_rate=.06,l2_regularization=2,early_stopping=False,random_state=12))]:
        weight=w[fit]/w[fit].mean()
        kw={'logisticregression__sample_weight' if name=='logistic' else 'sample_weight':weight}
        model.fit(x[fit],y[fit],**kw)
        probs[name]=model.predict_proba(x)
    pooled=np.mean(list(probs.values()),axis=0)
    probs['pool']=pooled
    z=meta(x,pooled)
    stack=make_pipeline(StandardScaler(),LogisticRegression(C=.2,max_iter=2000))
    stack.fit(z[cal],y[cal],logisticregression__sample_weight=w[cal]/w[cal].mean())
    probs['nasab12']=stack.predict_proba(z)
    return probs

def loss(y,accept,c):
    return np.where(accept,c*(y!=0),(y!=2).astype(float))

def tuned(s,y,w,cal,c):
    # Threshold on confidence. Include both always reject and always issue.
    best=min([math.inf,*np.unique(s[cal])],key=lambda t:(
        round(np.dot(w[cal],loss(y[cal],s[cal]>=t,c)),10),-t))
    return s>=best

def outcomes(rows,split,w):
    x,y,ids=matrix(rows,'mix')
    probs=train(x,y,split,w)
    cal=split=='cal'
    for c in COSTS:
        yield c,'review',y,ids,np.zeros(len(x),bool)
        yield c,'mandatory',y,ids,np.ones(len(x),bool)
        yield c,'exact',y,ids,x[:,0]==0
        for rule in ['line','token','grams','indel','mix']:
            a,b,k=matrix(rows,rule)
            for label,s in [('similarity',-a[:,0]),('ratio',-a[:,3])]:
                yield c,rule+'_'+label,b,k,tuned(s,b,w,cal,c)
        for name,p in probs.items():
            yield c,name,y,ids,np.array([decision(row,c) for row in p])
            if name!='nasab12':
                yield c,name+'_tuned',y,ids,tuned((p[:,0]+p[:,1])/(1-p[:,0]+1e-9),y,w,cal,c)

def run(d):
    rows,split,names,w=make(d)
    test=split=='test'
    summary=[]
    projects=[]
    ledger=[]
    for c,m,y,ids,a in outcomes(rows,split,w):
        v=loss(y,a,c)
        present=test&(y!=2)
        absent=test&(y==2)
        cost=[]
        for n in sorted(set(names[test])):
            g=test&(names==n)
            cost.append(v[g].mean())
            projects.append(dict(cost=c,method=m,project=n,loss=cost[-1],
                alerts=int(a[g].sum()),wrong=int((a[g]&(y[g]!=0)).sum())))
        issued=int(a[test].sum())
        wrong=int((a[test]&(y[test]!=0)).sum())
        summary.append(dict(cost=c,method=m,macro_loss=np.mean(cost),issued=issued,wrong=wrong,
            selective_error=wrong/issued if issued else '',coverage=a[test].mean(),
            recall=(a[present]&(y[present]==0)).mean(),missing_false=a[absent].mean(),
            wrong_present=int((a[present]&(y[present]==1)).sum())))
        for j in np.where(test)[0]:
            r=rows[j]
            charge=sum(r['payload'])+r['metadata']+6*2048
            assert charge<=1572864
            ledger.append(dict(cost=c,method=m,repo=names[j],commit=r['commit'],missing=int(y[j]==2),
                selected=ids[j] if a[j] else '',loss=v[j],charge=charge))
    write('compare12.csv',summary)
    write('projects12.csv',projects)
    write('decisions12.csv',ledger)
    def losses(m):return np.array([r['loss'] for r in projects if r['cost']==5 and r['method']==m])
    paired=[]
    for r in summary:
        if r['cost']!=5 or r['method']=='nasab12':continue
        delta=np.round(losses(r['method'])-losses('nasab12'),12)
        wins=int(sum(delta>0))
        losses_n=int(sum(delta<0))
        n=wins+losses_n
        rng=np.random.default_rng(12)
        boot=rng.choice(delta,size=(10000,len(delta))).mean(axis=1)
        paired.append(dict(method=r['method'],advantage=delta.mean(),wins=wins,losses=losses_n,
            low=np.quantile(boot,.025),high=np.quantile(boot,.975),
            p=sum(math.comb(n,k) for k in range(wins,n+1))/2**n))
    adj=0
    for i,r in enumerate(sorted(paired,key=lambda r:r['p'])):
        adj=max(adj,min(1,(len(paired)-i)*r['p']))
        r['holm']=adj
    write('paired12.csv',paired)
    active=next(r for r in summary if r['method']=='nasab12' and r['cost']==5)
    print('gate',all(r['advantage']>.01 and r['low']>0 and r['holm']<.05 for r in paired)
          and active['recall']>=.25 and active['selective_error']<=.1)
    print('mean charge',np.mean([r['charge'] for r in ledger]),active)
if __name__=='__main__':
    lock={s:sha(Path(s).read_bytes()) for s in LOCK}
    if sys.argv[1:]==['--lock']:
        with (R/'lock12.json').open('x') as f:json.dump(lock,f,indent=2)
    else:
        if lock!=load(R/'lock12.json'):raise ValueError('locked inputs changed')
        run(load(R/'data12.json'))
