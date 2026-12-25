"""Run from frozen panels. Development and final scoring use disjoint labels."""
from data22 import parts,Path,R,sha,load,save,sys,owner
from model22 import *
from model19 import write,candidate,match,area
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import warnings
warnings.filterwarnings('ignore',message='X does not have valid feature names.*')
POLICIES=['random','cheap','entropy','uncertain','boundary','separate','value','hybrid','spread']

def order(rows):
    # Deterministic query and panel content tie-break, independent of the chronological labels.
    return sorted(rows,key=lambda r:sha(str(r['digests']).encode()))

def lock(create=False):
    files=['PLAN22.md','nasab/steps22.py','model22.py','bench22.py','infer22.py','broker22.py','data22.py',
        'context22.py','extract22.py','gather22.py','set22.json','results/inventory22.json','results/pilot22.csv','results/refined22.csv',
        'results/lock21.json','replay21.py','previous22.py','pretrain22.py','detect22.py','results/cal22.json']+[f'results/steps{v}_22.json' for v in range(18,23)]
    import bench21
    bench21.lock()
    d={n:sha(Path(n).read_bytes()) for n in files}
    f=R/'lock22.json'
    if create:
        if f.exists():raise ValueError('existing lock')
        save(f,d)
    elif load(f)!=d:raise ValueError('lock mismatch')

def binary(rows,present,good=None):
    y=labels(rows)
    if good is None:good=np.array([candidate(r)==r['truth'] for r in rows])
    return dict(brier=np.mean((present-(y==1))**2),auc=roc_auc_score(y==1,present),band=area(good,present,y==1),
                error35=match(good,present,y==1,.35)['error'])

def evaluate(rows,p,good):
    y=labels(rows);q=pmf(p)
    med=1+np.sum(p<.5,axis=1)
    return dict(rps=loss(p,y).mean(),mae=np.mean(abs(y-med)),accuracy=np.mean(q.argmax(axis=1)+1==y),
        nll=-np.mean(np.log(q[np.arange(len(y)),y-1].clip(1e-8))),**binary(rows,p[:,0],good))

def run(final):
    if final:lock()
    a,t,cal,c=parts(final)
    cal,c=order(cal),order(c)
    print('sizes',len(a),len(t),len(cal),len(c),flush=True)
    engine=Engine(a,t)
    print('weights',*[v.round(3) for _,v in engine.models],flush=True)
    scores=[];post=[];access=[]
    keys=list(map(candidate,c))
    good=np.array([r['truth']==key for r,key in zip(c,keys)])
    calgood=np.array([candidate(r)==r['truth'] for r in cal])
    for h,j in zip(engine.raw(cal,POLICIES),engine.raw(c,POLICIES),strict=True):
        key,z,_,calcost,_=h
        name,p,base,cost,limit=j
        assert name==key
        prob=calibrator(z,labels(cal))(p)
        f=LogisticRegression(C=1).fit(z,calgood)
        pc=np.minimum(prob[:,0],f.predict_proba(p)[:,1])
        issue=5*(1-pc)<prob[:,0]
        wrong=sum(issue&~good)
        recall=sum(issue&good)/sum(labels(c)==1)
        assert np.all(cost+base<=MAX) and cost.sum()<=limit
        scores.append(dict(model=name,**evaluate(c,prob,good),issued=sum(issue),wrong=wrong,recall=recall,paid=sum(cost>0),budget=limit,spent=cost.sum(),
                  total=(base+cost).sum(),maximum=(base+cost).max()))
        if final:
            from infer22 import PRIMARY
            if name==PRIMARY:
                access.extend(dict(model=name,support=b) for b in np.r_[calcost,cost])
            for i,r in enumerate(c):
                post.append(dict(model=name,index=i,candidate=keys[i],correct=pc[i],steps=r['steps'],base=base[i],support=cost[i],
                   p1=prob[i,0],p12=prob[i,1],p123=prob[i,2]))
    out=sorted(scores,key=lambda r:r['rps'])
    write('summary22.csv' if final else 'refined22.csv',out)
    if final:write('probs22.csv',post);write('access22.csv',access)
    for v in out:
        if v in out[:4] or v['model'].startswith('blend'):print(v['model'],round(v['rps'],6),round(v['mae'],4),round(v['brier'],5),v['paid'],flush=True)
if __name__=='__main__':
    with threadpool_limits(1):
        if '--lock' in sys.argv:lock(True)
        else:run('--test' in sys.argv)


