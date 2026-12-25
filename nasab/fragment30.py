"""Measure residual edit components and recurrence across four anonymous snapshots."""
import re
import numpy as np
from collections import Counter
from functools import lru_cache
from rapidfuzz.distance import Levenshtein

NAME=re.compile(rb'[a-zA-Z_]\w{2,}')
DEF=re.compile(rb'^(\s*)(?:async\s+)?(?:def|class)\s+(\w+)')
IGNORE=set(b'def class import for from self return and not True False None elif else while with print int str float list dict assert try except raise pass'.split())

@lru_cache(maxsize=2048)
def scope(src):
    lines=src.splitlines()
    active=[];owner=[]
    for line in lines:
        if line.strip() and not line.lstrip().startswith(b'#'):
            indent=len(line)-len(line.lstrip())
            while active and active[-1][0]>=indent:active.pop()
            m=DEF.match(line)
            if m:active.append((indent,m[2]))
        owner.append(active[-1][1] if active else None)
    return lines,owner

@lru_cache(maxsize=4096)
def patch(src,dst):
    a,au=scope(src);b,bu=scope(dst)
    parts=[];last=None
    for op in Levenshtein.editops(a,b):
        if last is None or max(op.src_pos-last.src_pos,op.dest_pos-last.dest_pos)>3:
            parts.append([set(),set(),set(),0])
        last=op
        h=parts[-1];h[-1]+=1
        for ok,lines,o,i in [(op.tag!='insert',a,au,op.src_pos),(op.tag!='delete',b,bu,op.dest_pos)]:
            if ok:
                h[0].update(set(NAME.findall(lines[i]))-IGNORE)
                if o[i]:h[1].add(o[i])
                if len(lines[i].strip())>6:h[2].add(lines[i].strip())
    return sorted(parts,key=lambda h:-h[3])[:48]

def digest(parts):
    return [set().union(*(h[j] for h in parts)) for j in (0,1,2)]

def evidence30(query,candidate,others):
    current=[patch(a,b) for a,b in zip(candidate,query)]
    past=[[patch(a,b) for a,b in zip(candidate,row)] for row in others]
    history=[digest(sum((r[i] for r in past),[])) for i in (0,1)]
    nodes=[(i,h) for i,side in enumerate(current) for h in side]
    total=max(1,sum(h[3] for i,h in nodes))
    v=[]
    for j in range(3):
        seen=np.array([bool(h[j]&history[i][j]) for i,h in nodes])
        counts=[h[-1] for i,h in nodes]
        repeated=sum(c for c,k in zip(counts,seen) if k)
        common=[len(h[j]&history[i][j])/max(1,len(h[j])) for i,h in nodes]
        v.extend([repeated/total,np.log1p(repeated),np.log1p(total-repeated),
                  max(common,default=0),sum(common)/max(1,len(nodes))])
    for level in [0,1]:
        ids=list(range(len(nodes)))
        def root(i):
            while ids[i]!=i:i=ids[i]
            return i
        for k,(i,h) in enumerate(nodes):
            for m in range(k):
                j,u=nodes[m]
                related=(i==j and h[1]&u[1]) or (i!=j and (h[0]&u[1] or u[0]&h[1]))
                if related or (level and len(h[0]&u[0])>=2):ids[root(m)]=root(k)
        mass=Counter();arms=Counter()
        for k,(i,h) in enumerate(nodes):
            group=root(k);mass[group]+=h[3];arms[group,i]+=h[3]
        isolated=[n for g,n in mass.items() if not min(arms[g,0],arms[g,1])]
        ranks=sorted(mass.values(),reverse=True)+[0,0]
        v.extend([np.log1p(len(mass)),ranks[0]/total,ranks[1]/total,np.log1p(total-ranks[0]),
                  sum(isolated)/total,np.log1p(len(isolated)),max(isolated,default=0)/total])
    def profile(pair):
        return np.log1p(np.sort([[len(side),sum(h[3] for h in side),*map(len,digest(side))] for side in pair],axis=0).ravel())
    old=np.stack(list(map(profile,past)))
    new=profile(current)
    return np.r_[v,new,new-old.min(0),new-old.mean(0),new-old.max(0)]
