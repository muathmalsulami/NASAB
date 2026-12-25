from data19 import owner,partition,load,sha,R
from bench17 import anonymous
def tag(rows):
    for a,b in zip(rows[::2],rows[1::2],strict=True):
        assert a['truth'] and not b['truth'] and a['commit']==b['commit']
        j=a['ids'].index(a['truth'])
        k=a['ids'].index(a['ordered'][1])
        sim=1-max(g[j][k] for g in a['graphs'])
        close=a['gap']==1 and sim>=.95
        nearq=max(g[k][4] for g in a['pairs'])<=.05
        double=all(any(max(g[l][m] for g in r['graphs'])<=.05 for l in range(4) for m in range(l)) for r in (a,b))
        for r in (a,b):
            r.update(near=close,strict=close and sim>=.99,querynear=close and nearq,double=close and double)
    return rows
def data(name):
    rows=tag(load(R/(name+'.json')))
    for r,v in zip(rows,load(R/(name+'_links20.json')),strict=True):
        if v['check']!=sha(str(r['digests']).encode()):raise ValueError('join')
        r['links']=v['links']
    return rows
def masked(rows):
    return [dict(anonymous(r),links=r['links']) for r in rows]
def partition20(rows):
    counts={}
    for r in rows:counts[owner(r)]=counts.get(owner(r),0)+int(r['near'])
    sizes=[[0,0,0] for _ in range(3)]
    d={}
    for o in sorted(counts,key=lambda o:(-counts[o],sha(('20/'+o).encode()))):
        j=min(range(3),key=lambda i:sizes[i])
        d[o]=j
        sizes[j][0]+=counts[o];sizes[j][1]+=1
    return [[r for r in rows if d[owner(r)]==i] for i in range(3)]
def folds(test=False):
    from model17 import groups
    a,b,c=groups()
    d=data('prior17')
    train={owner(r) for r in a}
    cohorts=[[r for r in d if owner(r) in train]+data('fresh17'),
             [r for r in d if owner(r) not in train],data('fresh18'),data('fresh19')]
    if test:
        fresh=data('fresh20')
        names=sorted({owner(r) for r in fresh},key=lambda n:sha(('reserved20/'+n).encode()))
        reserve=set(names[::4])
        cohorts.extend([[r for r in fresh if owner(r) in reserve],[r for r in fresh if owner(r) not in reserve]])
    parts=[];owners=set();blobs=set()
    for g in cohorts:
        assert not owners.intersection(map(owner,g))
        owners.update(map(owner,g))
        for part in partition20(g):
            h={s for r in part for s in r['digests']}
            assert not h.intersection(blobs)
            blobs.update(h)
        parts.append(partition20(g))
    return [(parts[0][j],parts[1][j],[r for r in parts[-2][j] if r['near']],parts[-1][j]) for j in range(3)]
if __name__=='__main__':
    for name in ['prior17','fresh17','fresh18','fresh19']:
        rows=tag(load(R/(name+'.json')))
        print(name,len(rows),[sum(r[k] for r in rows) for k in ('near','strict','querynear','double')])
