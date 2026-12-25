"""Adaptive open-set attribution on a public fingerprint index."""
from collections import Counter
from math import log,exp
from .active10 import FEE, detect

def parts(ref,files):
    return Counter(tuple(r[f][0] for f in files) for r in ref.values())

def spread(c):
    n=sum(c.values())
    return 1-sum((a/n)**2 for a in c.values())

def shortlist(ref,seed,limit=8):
    # Greedy coverage of reference pairs, diversity and distinct separation patterns.
    options={}
    for f in sorted(next(iter(ref.values()))):
        if f=='@':continue
        labels=[row[f][0] for row in ref.values()]
        mask=sum(1<<(i*len(labels)+j) for i,a in enumerate(labels) for j,b in enumerate(labels[:i]) if a!=b)
        if mask:options[f]=mask
    selected=[]
    masks=[]
    seen=0
    while options and len(selected)<limit:
        def utility(f):
            m=options[f]
            price=FEE+sum(r[f][1] for r in ref.values())/len(ref)
            gain=4*(m&~seen).bit_count()+m.bit_count()
            return gain+min(((m^x).bit_count() for x in masks),default=0),-price
        f=max(options,key=utility)
        seen|=options[f]
        masks.append(options.pop(f))
        selected.append(f)
    return selected or list(seed[:limit])

def adaptive(ref,menu,fetch,cap):
    ids=list(ref)
    trace=[]
    unseen=list(menu)
    used=[]
    f='@'
    for step in range(4):
        key,size=fetch(f,None if f=='@' else cap-FEE)
        if size<0 or (f!='@' and size+FEE>cap):raise ValueError('response cost')
        if f!='@':cap-=size+FEE
        ids=[i for i in ids if key is not None and ref[i][f][0]==key]
        trace.append((f,size,len(ids),'cut' if key is None else 'absent' if key=='-' else 'ok'))
        used.append(f)
        if not ids or step==3:break
        choices=[x for x in unseen if max(ref[i][x][1] for i in ids)+FEE<=cap]
        if not choices:break
        # Prefer files that also distinguish nearby releases with similar evidence.
        w={i:1/(1+sum(ref[i][x][0]!=ref[ids[0]][x][0] for x in used))**2 for i in ref}
        def value(x):
            now=Counter(ref[i][x][0] for i in ids)
            divergence=sum(w[i]*(1-now[ref[i][x][0]]/len(ids)) for i in ref)/sum(w.values())
            price=FEE+sum(ref[i][x][1] for i in ids)/len(ids)
            return (4*spread(now)+divergence+spread(parts(ref,[x]))/5)/(price**0.35)
        f=max(choices,key=value)
        unseen.remove(f)
    return trace

def evidence(ref,seed,fetch,cap,method,menu=None):
    if cap<0 or not ref:raise ValueError('invalid panel')
    if menu is None:menu=shortlist(ref,seed)
    if method=='active':
        trace=adaptive(ref,menu,fetch,cap)
    else:
        restricted=method.startswith('seed_')
        _,trace=detect(ref,seed if restricted else menu,fetch,cap,method.removeprefix('seed_'))

    # Reconstruct surviving identifiers from paid answers recorded by a wrapper.
    return trace

def assess(ref,seed,fetch,cap,method='active',menu=None):
    answers={}
    def read(f,b):
        key,size=fetch(f,b)
        answers[f]=key
        return key,size
    trace=evidence(ref,seed,read,cap,method,menu)
    survivors=[i for i,r in ref.items() if all(r[f][0]==key for f,key in answers.items())]
    count=len(survivors)
    groups=parts(ref,answers)
    sizes=Counter(groups.values())
    n=len(ref)
    uniqueness=sizes[1]/n
    # Leave-one-out matched mass versus known mass with the same support.
    unknown=(count+1)*sizes[count+1]+1
    known=count*sizes[count]+1
    prior=unknown/(unknown+known)
    diversity=spread(groups)
    features=[1,log(prior),-log(1-prior),uniqueness,diversity,log(1+count),
              float(count==1),len(trace)/4,sum(t[-1]=='absent' for t in trace)/4]
    return dict(trace=trace,compatible=survivors,features=features,proxy=prior,
                cut=trace[-1][-1]=='cut',positive=any(t[-1]=='ok' for t in trace))

def sigmoid(z):return 1/(1+exp(-max(-30,min(30,z))))
def predict(x,w):return sigmoid(sum(a*b for a,b in zip(x,w)))

def fit(samples,width=9):
    # Regularized logistic regression, Newton iterations with partial pivoting.
    w=[0.]*width
    for _ in range(25):
        a=[[float(i==j)*(0.1 if i==0 else 2) for j in range(width)]+[-w[i]*(0.1 if i==0 else 2)] for i in range(width)]
        for x,y in samples:
            p=predict(x,w)
            for i,line in enumerate(a):
                line[-1]+=x[i]*(y-p)
                for j in range(width):line[j]+=p*(1-p)*x[i]*x[j]
        for i in range(width):
            j=max(range(i,width),key=lambda k:abs(a[k][i]))
            a[i],a[j]=a[j],a[i]
            a[i]=[v/a[i][i] for v in a[i]]
            for k in range(width):
                if k!=i:a[k]=[v-a[k][i]*u for v,u in zip(a[k],a[i])]
        w=[v+row[-1] for v,row in zip(w,a)]
        if max(abs(row[-1]) for row in a)<1e-7:break
    return w

def probability(ev,weights):
    if ev['cut']:return 0.5
    if not ev['compatible']:return 1.
    return predict(ev['features'],weights)

