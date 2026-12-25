from nasab.rank18 import learners,mine
from model17 import compact,sites,owner,weights,write,LogisticRegression,match,labels,np
from data18 import folds
from bench17 import anonymous
from scipy.special import expit,logit

def design(rows):
    ids=[];x=[]
    for r in rows:
        j,v,_=sites(r,'sites_full')
        ids.append(r['ids'][j])
        x.append(np.r_[compact(r),v])
    return ids,np.asarray(x)

def fit18(a,b,c,refined=True):
    keys,x=design(a)
    k=len(b)
    ids,z=design(b+c)
    y,known=labels(a,keys)
    w=weights(a)
    hard,oof=mine(x,y,~known,np.array(list(map(owner,a))))
    raw=learners(x,y,w,hard,z)
    correct,pres=labels(b,ids[:k])
    # Scale and combine without using application-panel statistics.
    def norm(v):return (v-v[:k].mean())/max(v[:k].std(),1e-8)
    mix=lambda *names:np.mean([norm(raw[name]) for name in names],axis=0)
    raw['rank18']=mix('pair_hard','linear_pair','extra')
    raw['no_mining']=mix('pair_uniform','extra')
    raw['tail18']=mix('pair_hard','point_uniform','extra')
    raw['tail_uniform']=mix('pair_uniform','point_uniform','extra')
    raw['pair_tree']=mix('pair_hard','extra')
    raw['point_tree']=mix('point_uniform','extra')
    raw['rank_pool']=mix('pair_hard','pair_uniform','extra','point_uniform','linear_pair')
    if refined:
        from refine18 import refine
        raw=refine(raw,x,y,w,hard,z,k)
    out={}
    for name,v in raw.items():
        score=norm(v)
        def calibrate(y):
            clf=LogisticRegression(C=.25,max_iter=500)
            clf.fit(score[:k,None],y,sample_weight=weights(b))
            return expit(clf.intercept_[0]+max(0,clf.coef_[0,0])*score[k:])
        good=calibrate(correct)
        # P(correct) <= P(present)
        present=np.maximum(good,calibrate(pres))
        out[name]=(score[k:],good,present)
    return ids[k:],out,oof

def evaluate18(i,a,b,c,refined=True):
    ids,m,oof=fit18(a,b,[anonymous(r) for r in c],refined)
    good,present=labels(c,[r['ids'][ord(k)-97] for r,k in zip(c,ids)])
    return [dict(fold=i,model=name,**{'err'+str(j):match(good,v,present,j/100)['error'] for j in (20,35,50)})
            for name,(v,p,q) in m.items()]

if __name__=='__main__':
    table=[r for i,f in enumerate(folds()) for r in evaluate18(i,*f,refined=False)]
    write('pilot18.csv',table)
    for name in dict.fromkeys(r['model'] for r in table):
        r=[z['err35'] for z in table if z['model']==name]
        print(name,np.round(r,4),round(np.mean(r),5))
