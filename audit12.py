"""Exploratory robustness checks after seeing the locked results."""
from bench12 import *
from sklearn.isotonic import IsotonicRegression
from cases12 import batch
import ast,warnings
from statistics import mean
def structural(b):
    tree=ast.parse(b.decode('utf-8-sig'))
    for node in ast.walk(tree):
        if isinstance(node,(ast.Module,ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):
            if ast.get_docstring(node) is not None:del node.body[0]
    return ast.dump(tree)

def flags(base,d):
    source=load(R/'cases12.json')
    out={}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for n in d['groups']:
            entries=source[n]['cases']
            blobs=batch(base/sha(n.encode())[:16],sorted({q for r in entries for q in [r['query'],r['refs'][0]]}))
            for r in entries:
                try:diff=structural(blobs[r['query']])!=structural(blobs[r['refs'][0]])
                except (SyntaxError,ValueError,RecursionError):diff=False
                out[r['commit']]=diff and not r['path'].endswith('__about__.py')
    save(R/'structure12.json',out)

def audit(d):
    rows,split,names,w=make(d)
    test=split=='test'
    cal=split=='cal'
    ok=load(R/'structure12.json')
    structural=test&np.array([ok[r['commit']] for r in rows])
    x,y,ids=matrix(rows,'mix')
    p=train(x,y,split,w)
    masks={'all':test,'structural':structural,'without_semver':test&(names!='python-semver/python-semver')}
    out=[]
    risk=[]
    result=[]
    for m,z in p.items():
        # Break-even cost from model. Larger means more reliable.
        s=(1-z[:,2])/np.maximum(1-z[:,0],1e-9)
        iso=IsotonicRegression(out_of_bounds='clip').fit(s[cal],(y[cal]==0).astype(int),sample_weight=w[cal])
        adj=iso.predict(s)
        for c in COSTS:
            for label,a in [('raw',s>c),('unique',(s>c)&(x[:,2]>1e-10)),
                ('isotonic',(c*(1-adj)<1-z[:,2])&(x[:,2]>1e-10))]:
                for group,g in masks.items():
                    v=loss(y,a,c)
                    avg=mean(float(v[g&(names==n)].mean()) for n in sorted(set(names[g])))
                    result.append(dict(cost=c,group=group,model=m,rule=label,cases=int(g.sum()),macro_loss=avg,
                            issued=int(a[g].sum()),errors=int((a[g]&(y[g]!=0)).sum()),
                            recall=a[g&(y==0)].sum()/max(1,sum(g&(y!=2)))))
        # Matched coverage without using test outcome labels to choose cases.
        order=sorted(np.where(test)[0],key=lambda j:(-s[j],sha((rows[j]['query']+str(rows[j]['ids'])).encode())))
        for k in (30,60,93,115,180,303):
            wrong=sum(int(y[j]!=0) for j in order[:k])
            out.append(dict(method=m,issued=k,errors=wrong,selective_error=wrong/k))
        if m=='nasab12':
            for j in order:
                r=rows[j]
                risk.append(dict(repo=r['repo'],commit=r['commit'],present=int(y[j]!=2),best=ids[j],correct=int(y[j]==0),
                         p_correct=z[j,0],p_wrong_present=z[j,1],p_missing=z[j,2],break_even=s[j],
                         structural=int(structural[j])))
    write('stress12.csv',result)
    write('matched12.csv',out)
    write('probabilities12.csv',risk)
if __name__=='__main__':
    d=load(R/'data12.json')
    if len(sys.argv)>1:flags(Path(sys.argv[1]),d)
    audit(d)

