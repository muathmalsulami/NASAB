"""Edit templates and residual mass; no paths, IDs, dates, or other queries."""
from collections import Counter
from functools import lru_cache
from rapidfuzz.distance import Levenshtein
import numpy as np
import re
from .motif27 import TOK,shape

def core(a,b):
    i=0
    while i<min(len(a),len(b)) and a[i]==b[i]:i+=1
    j=0
    while j<min(len(a),len(b))-i and a[-1-j]==b[-1-j]:j+=1
    return a[i:len(a)-j],b[i:len(b)-j]

@lru_cache(maxsize=2048)
def changes(q,r):
    a=r.splitlines();b=q.splitlines()
    groups=[];prev=None
    for op in Levenshtein.editops(a,b):
        if prev is None or max(op.src_pos-prev.src_pos,op.dest_pos-prev.dest_pos)>2:
            groups.append([set() for _ in range(5)]+[0])
        prev=op
        x=a[op.src_pos] if op.tag!='insert' else b''
        y=b[op.dest_pos] if op.tag!='delete' else b''
        u,v=core(TOK.findall(x),TOK.findall(y))
        g=groups[-1]
        g[-1]+=1
        if u or v:
            g[0].add((tuple(u),tuple(v)))
            g[1].add((tuple(map(shape,u)),tuple(map(shape,v))))
        else:g[1].add((op.tag,len(y)-len(x)))
        for sign,words in enumerate([u,v]):
            for w in words:
                for chunk in re.findall(rb'[A-Z]+(?=[A-Z][a-z]|$)|[A-Z]?[a-z]+|[0-9]+',w):
                    if len(chunk)>=3:g[2].add((sign,chunk.lower()))
        g[3].add((op.tag,not (u or v),x.lstrip().startswith(b'#') or y.lstrip().startswith(b'#')))
        for seq in [x,y]:
            g[4].update(t for t in TOK.findall(seq) if len(t)>=4)
    return sorted(groups,key=lambda g:-g[-1])[:80]

def sync(q,r):
    sides=[changes(a,b) for a,b in zip(q,r,strict=True)]
    z=[]
    for j in range(5):
        counts=[Counter(w for g in side for w in g[j]) for side in sides]
        common=counts[0]&counts[1]
        z.extend([np.log1p(len(common)),sum(common.values())/max(1,sum((counts[0]|counts[1]).values()))])
        rows=[]
        for i,side in enumerate(sides):
            other=counts[1-i]
            total=sum(g[-1] for g in side)
            free=[g[-1] for g in side if g[j].isdisjoint(other)]
            unique=sum(g[-1] for g in side if not any(other[w] or counts[i][w]>1 for w in g[j]))
            rows.append([np.log1p(sum(free)),max(free,default=0)/max(1,total),
                         unique/max(1,total),len(free)/max(1,len(side))])
        z.extend(np.sort(rows,axis=0).ravel())
    return np.asarray(z)
