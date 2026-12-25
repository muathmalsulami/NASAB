from model25 import *
from nasab.value25 import descriptors,history
from scipy.special import logit,expit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from repeat24 import repeat
from nasab.probe24 import features
EXTERNAL=['static','cheap','dynamic','shuffle0','shuffle1','shuffle2','shuffle3','shuffle4','entropy','cover']
def replay(value,cases,reads):
    p=[]
    for c,g in zip(cases,reads):
        prior=np.diff([0,*c.prior,1.])
        used={};d=descriptors(c)
        for j,m in g.items():
            if m!=-2:
                q=value.likelihood(np.r_[d[j],history(c,used)][None])[:,0]
                prior*=q if m==-1 else 1-q
                prior/=prior.sum()
            used[j]=m
        p.append(np.cumsum(prior)[:3])
    return np.array(p)
def query(cases,reader,value,limit,m):
    if m in MODES:return acquire(cases,reader,value,limit,m)
    seed=int(m[7:]) if m.startswith('shuffle') else 24
    data,cost,events=pick(cases,reader,m,limit,seed)
    return data,cost,[(*e,0.) for e in events],replay(value,cases,data)
def stacking(p,post,heads):
    def logits(v):return logit(np.clip(v,.002,.998))
    return np.c_[logits(p),logits(post),logits(heads['mix']),logits(heads['lr']),logits(heads['gb']),logits(heads['et'])]
def train_meta(model,value):
    d=np.load(CACHE/'dev24.npz')
    x=[];y=[]
    for r,p in [(dataset('23'),d['cal']),(dataset('r'),d['dev'])]:
        cases,reader=inputs(r,p)
        for name,rate in [('bayes',.12),('static',.06),('shuffle2',.24)]:
            reads,cost,events,post=query(cases,reader,value,budget(cases,rate),name)
            x.append(stacking(p,post,model.predict(cases,reads)));y.append(labels(r))
    X=np.vstack(x);Y=np.hstack(y)
    return [make_pipeline(StandardScaler(),LogisticRegression(C=.025,max_iter=500)).fit(X,Y<=k) for k in (1,2,3)]
def evaluate_heads(meta,p,post,heads):
    f=stacking(p,post,heads)
    s=np.sort(np.array([h.predict_proba(f)[:,1] for h in meta]).T,axis=1)
    fusion=.7*heads['mix']+.3*post
    return {'joint':s,'fusion':fusion,'shrink':.5*(fusion+s),'post':post,'matched':heads['mix']}
def revised(meta,model,value,rows,p,rate,modes):
    cases,reader=inputs(rows,p)
    for m in modes:
        read,cost,events,post=query(cases,reader,value,budget(cases,rate),m)
        for k,v in evaluate_heads(meta,p,post,model.predict(cases,read)).items():yield k+'_'+m,v,cost,events
def develop():
    model=joblib.load(CACHE/'model24.bin')
    value=train_value()
    meta=train_meta(model,value)
    engine=load_engine()
    cal=cohorts()[0];dev=repeat()
    table=[]
    for r,key in [(cal,'cal'),(dev,'dev')]:
        p=engine.stage(design(r),0)['blend']
        if key=='cal':z=p
    names=MODES+EXTERNAL[:4]
    for a,b in zip(revised(meta,model,value,cal,z,MAIN,names),revised(meta,model,value,dev,p,MAIN,names),strict=True):
        n,raw,c,e=b
        prob=calibrator(a[1],labels(cal))(raw)
        table.append(dict(model=n,rps=loss(prob,labels(dev)).mean(),spent=sum(c),reads=len(e)))
    table.sort(key=lambda r:r['rps']);print(table[:4]);write('refined25.csv',table)
if __name__=='__main__':
    with threadpool_limits(1):develop()
