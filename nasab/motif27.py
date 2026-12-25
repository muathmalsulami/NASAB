"""Directional edit coherence of the two paid query files and their fixed candidate."""
from rapidfuzz.distance import Levenshtein
import re
import numpy as np
from collections import Counter
from functools import lru_cache

TOK=re.compile(rb'[A-Za-z_]\w*|\d+|[^\s\w]')
def shape(token):
    if token.isdigit():return b'0'
    if token[:1].isalpha() or token.startswith(b'_'):
        return b'X'
    return token

@lru_cache(maxsize=256)
def hunks(q,r):
    old,new=r.splitlines(),q.splitlines()
    parts=[];prev=None
    for op in Levenshtein.editops(old,new):
        if prev is None or max(op.src_pos-prev.src_pos,op.dest_pos-prev.dest_pos)>2:
            parts.append([Counter(),Counter(),Counter(),0])
        a=TOK.findall(old[op.src_pos]) if op.tag!='insert' else []
        b=TOK.findall(new[op.dest_pos]) if op.tag!='delete' else []
        words,pattern,action,_=parts[-1]
        for sign,left,right in ((1,a,b),(-1,b,a)):
            for token,count in (Counter(left)-Counter(right)).items():
                if len(token)>1:words[sign,token]+=count
            if left:pattern[sign,tuple(map(shape,left))]+=1
        action[op.tag]+=1
        parts[-1][-1]+=1
        prev=op
    return sorted(parts,key=lambda p:-p[-1])[:64]

def coherence(q,r):
    u,v=[hunks(a,b) for a,b in zip(q,r,strict=True)]
    output=[np.log1p(len(u)+len(v)),np.log1p(min(len(u),len(v)))]
    for j in range(3):
        a,b=[sum((h[j] for h in side),Counter()) for side in (u,v)]
        shared=a&b
        cover=[sum(shared.values())/max(1,sum(t.values())) for t in (a,b)]
        output.extend([np.log1p(len(shared)),min(cover),max(cover)])
        miss=[]
        for side,other in [(u,b),(v,a)]:
            total=sum(h[-1] for h in side)
            isolated=[h[-1] for h in side if not any(k in other for k in h[j])]
            miss.append([sum(isolated)/max(1,total),np.log1p(len(isolated)),np.log1p(max(isolated,default=0))])
        output.extend(np.sort(miss,axis=0).ravel())
        if j==0:
            opposite=Counter({(-s,t):n for (s,t),n in b.items()})
            output.append(np.log1p(len(a&opposite)))
    return np.asarray(output)
