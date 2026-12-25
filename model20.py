"""Train absence ranking on disjoint owner panels, then calibrate on new owners."""
from data20 import folds,masked,owner
from model19 import candidate,labels,write,weights,StandardScaler,LogisticRegression,expit,logit,np,match
from model17 import compact
from nasab.rank18 import PARAMS,lgb,tree
from sklearn.metrics import roc_auc_score
from nasab.band19 import area

def arrays(g):
    return np.array([compact(r) for r in g]),np.array([r['links'] for r in g])

def train_heads(a,b,c):
    x,l=arrays(a)
    z,m=arrays(b+c)
    y=np.array([not r['truth'] for r in a])
    h=np.array([r['near'] for r in a])
    k=len(b)
    head={}
    for name,f,g in [('base',x,z),('links',l,m),('all',np.c_[x,l],np.c_[z,m])]:
        for specialist in [False,True]:
            mask=h if specialist else np.ones(len(y),bool)
            X=f[mask]; t=y[mask]
            prefix=name+('_near' if specialist else '_general')
            et=tree().fit(X,t)
            head[prefix+'_et']=logit(np.clip(et.predict_proba(g)[:,1],.005,.995))
            clf=lgb.train(dict(PARAMS,objective='binary'),lgb.Dataset(X,label=t.astype(int)),num_boost_round=85)
            head[prefix+'_gb']=clf.predict(g,raw_score=True,num_threads=1)
            assert np.all(t[1::2]) and not np.any(t[::2])
            scale=StandardScaler().fit(X)
            tx=np.clip(scale.transform(X),-5,5)
            delta=tx[1::2]-tx[::2]
            lr=LogisticRegression(C=.008,fit_intercept=False,max_iter=600)
            lr.fit(np.vstack([delta,-delta]),np.repeat([1,0],len(delta)))
            head[prefix+'_contrast']=lr.decision_function(np.clip(scale.transform(g),-5,5))
    return head

def mix(b,heads):
    k=len(b)
    near=np.array([r['near'] for r in b])
    y=np.array([not r['truth'] for r in b])
    def fit(names,mask,strength=.05,paired=True):
        mat=np.column_stack([heads[n] for n in names])
        z=np.clip(StandardScaler().fit(mat[:k][mask]).transform(mat),-5,5)
        f=z[:k][mask];t=y[mask]
        if paired:
            d=f[1::2]-f[::2]
            f=np.vstack([f,d,-d]);t=np.r_[t,np.ones(len(d)),np.zeros(len(d))]
        clf=LogisticRegression(C=strength,max_iter=500).fit(f,t)
        return clf.decision_function(z[k:])
    allrows=np.ones(k,bool)
    out={name:x[k:] for name,x in heads.items()}
    for name,names in [('fusion',list(heads)),('without_links',[n for n in heads if n.startswith('base')]),
                       ('without_contrast',[n for n in heads if 'contrast' not in n]),
                       ('without_near',[n for n in heads if 'near' not in n])]:
        out[name]=fit(names,near)
    out['unpaired']=fit(list(heads),near,paired=False)
    out['generic']=fit(list(heads),allrows)
    return out

def calibrate(raw,cal):
    # This function alone consumes calibration labels. Ordering is fixed before this step.
    k=len(cal)
    y,present=labels(cal,[candidate(r) for r in cal])
    def one(s,truth):
        X=(s-np.mean(s[:k]))/max(1e-8,np.std(s[:k]))
        clf=LogisticRegression(C=1,max_iter=500).fit(X[:k,None],truth)
        return expit(clf.intercept_[0]+max(0.,clf.coef_[0,0])*X[k:])
    absent,confidence=raw
    pa=one(absent,~present)
    pc=np.minimum(1-pa,one(confidence,y))
    return pa,pc

def metrics(rows,s,p):
    ids=list(map(candidate,rows))
    good,present=labels(rows,ids)
    y=~present
    return dict(brier=float(np.mean((p-y)**2)),auc=roc_auc_score(y,s),nll=float(-np.mean(np.log(np.clip(np.where(y,p,1-p),1e-12,1)))),
          error35=match(good,-s,present,.35)['error'],band=area(good,-s,present))

def develop(step=False):
    table=[]
    for i,(a,b,cal,c) in enumerate(folds()):
        c=[r for r in c if r['near']]
        heads=train_heads(a,b,masked(cal+c))
        out=mix(b,heads)
        if step:
            from refine20 import improve
            improve(b,heads,out)
        for name,s in out.items():
            pa,_=calibrate((s,-s),cal)
            table.append(dict(model=name,fold=i,**metrics(c,s[len(cal):],pa)))
    write(('refined' if step else 'pilot')+'20.csv',table)
    for n in dict.fromkeys(v['model'] for v in table):
        if n.startswith(('base','links','all')) and 'et' not in n:continue
        print(n,*(round(np.mean([v[k] for v in table if v['model']==n]),5) for k in ('brier','auc','error35','band')))
if __name__=='__main__':develop()
