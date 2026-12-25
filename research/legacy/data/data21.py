from data20 import data, partition20, owner, masked, sha, load, R
from model17 import groups

def split(rows,seed):
    names=sorted(set(map(owner,rows)),key=lambda o:sha((seed+o).encode()))
    reserve=set(names[::4])
    return [[r for r in rows if (owner(r) in reserve)==want] for want in [True,False]]

def cohorts(final=False):
    dev=data('fresh20')
    cal,test=split(data('fresh21') if final else dev,'reserved21/' if final else 'reserved20/')
    if final:
        assert not set(map(owner,dev)) & set(map(owner,cal+test))
        assert not {h for r in dev for h in r['digests']} & {h for r in cal+test for h in r['digests']}
    return assemble(cal,test)

def assemble(cal,test):
    names=set(map(owner,groups()[0]))
    d=data('prior17')
    route=[r for n in ['fresh18','fresh19'] for r in data(n) if r['gap']==1]
    parts=[]; owners=set(); blobs=set()
    for rows in ([r for r in d if owner(r) in names]+data('fresh17'),
                 [r for r in d if owner(r) not in names],route,cal,test):
        sets=partition20(rows)
        for g in sets:
            ns=set(map(owner,g))
            hs={s for r in g for s in r['digests']}
            assert not owners & ns and not blobs & hs
            owners.update(ns);blobs.update(hs)
        parts.append(sets)
    return list(zip(*parts))
