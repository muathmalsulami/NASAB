"""Estimate survival of a distinct text key. No downloads or learned weights required."""
from collections import Counter,defaultdict

def windows(seq,w):
    return [tuple(seq[i:i+w]) for i in range(len(seq)-w+1)]

def features(history,train,w=5):
    # Input history contains full module dictionaries at four observed revisions.
    owners=defaultdict(set)
    for i,seq in enumerate(train):
        for key in windows(seq,w):owners[key].add(i)
    snapshots=[]
    for rev in history:
        grams={name:Counter(windows(seq,w)) for name,seq in rev.items()}
        freq=Counter()
        for g in grams.values():freq.update(g)
        snapshots.append((grams,freq))
    current,counts=snapshots[-1]
    before=snapshots[-2][0]
    result=[]
    for name,items in current.items():
        prev=before.get(name,Counter())
        common=sum((items&prev).values())
        change=0 if prev==items else 1 if 2*common>=sum(items.values()) else 2
        for key,count in items.items():
            if key not in owners:continue
            pattern=sum(1<<i for i,(_,freq) in enumerate(snapshots[:-1]) if key in freq)
            age=0
            for _,freq in reversed(snapshots):
                if key not in freq:break
                age+=1
            signature=(pattern,age,change,int(counts[key]>1))
            mask=sum(1<<i for i in owners[key])
            result.append((mask,signature,count,key))
    return result

def classify(z,mode):
    pattern,age,change,common=z
    if mode=='age':return str(age)
    if mode=='churn':return str(change)
    if mode=='joint':return f'{age}/{change}/{common}'
    if mode=='pattern':return f'{pattern}/{change}'
    raise ValueError(mode)

def fit(cases,mode):
    # Each project contributes one unit of mass per observed feature group.
    rates=defaultdict(list)
    for rows,labels in cases:
        alive=Counter()
        seen=Counter()
        for mask,z,n,key in rows:
            g=classify(z,mode)
            seen[g]+=n
            if key in labels:alive[g]+=n
        for g in seen:rates[g].append(alive[g]/seen[g])
    return {g:round(10000*(1+sum(v))/(2+len(v))) for g,v in sorted(rates.items())}

def weights(rows,mode,model=None):
    out=Counter()
    for m,z,n,key in rows:
        if mode=='static':value=1
        elif mode=='persistent':value=z[1]
        elif mode=='additive':
            for i in range(m.bit_length()):
                if m&(1<<i):out[1<<i]+=n
            continue
        else:value=model.get(classify(z,mode),5000)
        if value:out[m]+=n*value
    return out

def weighted_problem(spec,weights):
    from .core import Problem,bits
    spans=[]
    pos=0
    for m,value in sorted(weights.items()):
        if type(value) is not int or value<=0 or not 0<m<1<<len(spec['ids']):
            raise ValueError('invalid evidence weight')
        spans.extend((i,0,pos,pos+value) for i in bits(m))
        pos+=value
    return Problem(**(spec|dict(durations=[max(1,pos)],worlds=[spans])))
