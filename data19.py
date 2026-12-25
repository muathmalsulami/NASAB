from model17 import groups,owner,load,R,sha
from collections import Counter

def partition(rows):
    # Allocate whole owners to three mutually exclusive experiments.
    counts=Counter(owner(r) for r in rows)
    labels={};size=[0]*3
    for n in sorted(counts,key=lambda n:(-counts[n],sha(('split19'+n).encode()))):
        k=min(range(3),key=lambda i:size[i])
        labels[n]=k
        size[k]+=counts[n]
    return [[r for r in rows if labels[owner(r)]==i] for i in range(3)]

def folds(test=False):
    a,b,d=groups()
    a+=load(R/'fresh17.json')
    cohorts=[a,b+d,load(R/'fresh18.json')]
    if test:cohorts.append(load(R/'fresh19.json'))
    owners=set();seen=set();parts=[]
    for g in cohorts:
        bad={owner(r) for r in g if owner(r) in owners or seen.intersection(r['digests'])}
        g=[r for r in g if owner(r) not in bad]
        owners.update(owner(r) for r in g)
        seen.update(h for r in g for h in r['digests'])
        parts.append(partition(g))
    used=set()
    for i in range(3):
        content={h for p in parts for r in p[i] for h in r['digests']}
        if used&content:raise ValueError('shared blobs across experiments')
        used.update(content)
    return [(parts[0][i],parts[1][i],parts[-1][i]) for i in range(3)]
if __name__=='__main__':
    for a,b,c in folds():print([(len(g),len(set(map(owner,g)))) for g in [a,b,c]])
