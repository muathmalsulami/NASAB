from nasab.steps22 import np,cdf,loss,pmf,blend,acquire,trace,catalog,extra,features,UNIT,RATE,MAX
from model17 import compact
from bench17 import anonymous
from sklearn.ensemble import ExtraTreesClassifier,RandomForestClassifier,ExtraTreesRegressor,HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from lightgbm import LGBMClassifier
from scipy.special import expit
from scipy.optimize import minimize

def clean(r):
    return dict(anonymous(dict(r,context=[])),links=r['links'])
def design(rows):
    view=[clean(r) for r in rows]
    return np.stack([np.r_[compact(r),trace(r),catalog(o)] for r,o in zip(view,rows)])
def labels(rows):return np.array([r['steps'] for r in rows])
def trained(name,x,y):
    def et():return ExtraTreesClassifier(n_estimators=160,min_samples_leaf=3,max_features=.4,n_jobs=1,random_state=22)
    if name=='ordinal':
        heads=[et().fit(x,v) for v in cdf(y).T]
        return lambda u:np.sort(np.stack([m.predict_proba(u)[:,1] for m in heads],axis=1),axis=1)
    m={'extra':et,'forest':lambda:RandomForestClassifier(n_estimators=130,min_samples_leaf=4,n_jobs=1,random_state=22),
       'boost':lambda:LGBMClassifier(n_estimators=75,num_leaves=12,reg_lambda=3,learning_rate=.055,verbosity=-1,n_jobs=1,random_state=22),
       'hist':lambda:HistGradientBoostingClassifier(max_iter=70,max_leaf_nodes=9,early_stopping=False,l2_regularization=3,random_state=22),
       'linear':lambda:make_pipeline(StandardScaler(),LogisticRegression(C=.02,max_iter=600))}[name]().fit(x,y)
    return lambda u:m.predict_proba(u).cumsum(axis=1)[:,:3]
NAMES=['extra','forest','boost','hist','linear','ordinal']

def calibrator(p,y):
    z=np.log(np.clip(p,.001,.999)/np.clip(1-p,.001,.999))
    def fn(w):
        a=z*w[0]+w[1:]
        v=cdf(y)
        grad=expit(a)-v
        return np.sum(np.logaddexp(0,a)-v*a)+np.sum(w*w),np.r_[np.sum(grad*z),grad.sum(0)]+2*w
    res=minimize(fn,[1.,0.,0.,0.],jac=True,method='L-BFGS-B',bounds=[(0,5)]+[(-5,5)]*3)
    if not res.success:raise ValueError(res.message)
    def apply(x):
        z=np.log(np.clip(x,.001,.999)/np.clip(1-x,.001,.999))
        return np.sort(expit(z*res.x[0]+res.x[1:]),axis=1)
    return apply

def gate_inputs(x,p):
    return np.c_[p,p*(1-p),x[:,-5:],x[:,-5]*p[:,0],x[:,-4]*p[:,0]]
def fit_gate(x,p,q,y):
    z=gate_inputs(x,p)
    target=loss(p,y)-loss(q,y)
    f=ExtraTreesRegressor(n_estimators=160,max_depth=4,min_samples_leaf=30,random_state=22).fit(z,target)
    return lambda x,p:f.predict(gate_inputs(x,p))

def entropy(p):
    return -np.sum(pmf(p)*np.log(pmf(p).clip(.00001)),axis=1)

def policy(name,x,p,gate):
    counts=np.maximum(x[:,-5],1)
    if name=='spread':
        # Prefer auxiliaries separating the content candidate from many rivals.
        return (p*(1-p)).sum(1)*(5-x[:,-3]+np.where(counts>1,5-x[:,-1],0))/counts
    if name=='value':return gate(x,p)/counts
    if name=='uncertain':return entropy(p)/counts
    if name=='entropy':return entropy(p)
    if name=='cheap':return 1/counts
    if name=='random':return np.random.default_rng(22).random(len(p))
    if name=='separate':return (x[:,-4]+x[:,-2]-x[:,-3]-x[:,-1])/counts
    if name=='boundary':return p[:,0]*(1-p[:,0])/counts
    if name=='hybrid':
        u=entropy(p)/counts
        v=gate(x,p)/counts
        return u/(1e-6+u.std())+.45*v/(1e-6+v.std())
    raise ValueError(name)

def buy(rows,x,p,gate,name,rate=RATE):
    base=np.array([r['base']+r['listing'] for r in rows])
    def read(j):
        r=rows[j]
        if 'read_support' in r:return r['read_support']()
        return extra(r),sum(t['bytes'] for t in r['context'])
    cost,files,limit=acquire(base,x[:,-5],policy(name,x,p,gate),read,rate)
    return base,cost,files,limit

class Engine:
    def __init__(self,a,t):
        x=design(a); z=design(t);y=labels(a)
        self.models=[];towers=[]
        for j in [False,True]:
            xx=np.c_[x,np.stack(list(map(extra,a)))] if j else x
            zz=np.c_[z,np.stack(list(map(extra,t)))] if j else z
            heads=[trained(n,xx,y) for n in NAMES]
            pred=np.stack([f(zz) for f in heads],axis=2)
            w=blend(pred,labels(t))
            self.models.append((heads,w))
            towers.append(pred@w)
        self.gate=fit_gate(z,*towers,labels(t))
        self.width=len(trace(clean(a[0])))+5
        self.simple=trained('extra',x[:,:-self.width],y)
        self.trace_only=trained('extra',x[:,-self.width:],y)
        # Learn whether to discount the second-stage update on support rows.
        delta=towers[1]-towers[0]
        self.trust=np.clip(np.sum(delta*(cdf(labels(t))-towers[0]),axis=0)/
                           (.02+np.sum(delta**2,axis=0)),0,1)
    def stage(self,x,j):
        heads,w=self.models[j]
        m=np.stack([f(x) for f in heads],axis=2)
        return {**dict(zip(NAMES,m.transpose(2,0,1))), 'blend':m@w,'average':m.mean(axis=2)}
    def raw(self,rows,policies,all_heads=True,rate=RATE):
        x=design(rows)
        v=self.stage(x,0)
        base=np.array([r['base']+r['listing'] for r in rows])
        zeros=np.zeros(len(rows),int)
        if all_heads:
            for n,p in v.items():yield n+'_base',p,base,zeros,0
            yield 'compact_extra',self.simple(x[:,:-self.width]),base,zeros,0
            yield 'trace_extra',self.trace_only(x[:,-self.width:]),base,zeros,0
            yield 'prior',np.tile([.25,.5,.75],(len(x),1)),base,zeros,0
        for name in policies:
            base,cost,files,limit=buy(rows,x,v['blend'],self.gate,name,rate)
            got=np.array(list(files),int)
            out={n:s.copy() for n,s in v.items()}
            if files:
                second=self.stage(np.c_[x[got],np.stack(list(files.values()))],1)
                for n in out:out[n][got]=second[n]
            out['tempered']=np.sort(v['blend']+self.trust*(out['blend']-v['blend']),axis=1)
            for n,p in out.items():
                if all_heads or n in ('blend','tempered'):yield n+'_'+name,p,base,cost,limit


