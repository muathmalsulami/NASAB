"""Single-file version ranking under natural edits. No commit identities enter."""
import re,math
from collections import Counter
from rapidfuzz.distance import Levenshtein,Indel
from rapidfuzz.fuzz import ratio

def profile(b):
    text=b.decode('utf-8-sig')
    lines=text.splitlines()
    tokens=re.findall(r'\w+|[^\w\s]',text)
    grams=Counter(zip(*(tokens[j:] for j in range(5))))
    return (lines,tokens,grams,Counter(lines))

def dice(a,b):
    return 2*sum((a&b).values())/max(1,sum(a.values())+sum(b.values()))

def pair(q,r):
    a,t,x,h=q
    b,u,y,k=r
    # Measure distinct edit sites and how much of the change is localized.
    ops=Levenshtein.editops(a,b)
    gaps=[max(m.src_pos-l.src_pos,m.dest_pos-l.dest_pos) for l,m in zip(ops,ops[1:])]
    count=len(ops)
    clusters=[int(bool(count))+sum(g>v for g in gaps) for v in (1,4,12,40)]
    span=0 if not ops else max(ops[-1].src_pos-ops[0].src_pos,ops[-1].dest_pos-ops[0].dest_pos)
    return [count/max(1,len(a),len(b)),1-ratio(t,u)/100,1-dice(x,y),1-dice(h,k),
            Indel.normalized_distance(a,b),math.log1p(count),*map(math.log1p,clusters),
            span/max(1,len(a),len(b)),math.log1p(span),abs(len(a)-len(b))/max(1,count),
            math.log1p(len(a)),sum(gaps)/max(1,count)]

def extract(q,refs):
    if len(refs)!=4 or len(set(refs.values()))!=4:raise ValueError('need four distinct reference payloads')
    # Hash order only resolves score ties reproducibly.
    import hashlib
    ids=sorted(refs,key=lambda i:hashlib.sha256(refs[i]).digest())
    z=profile(q)
    profiles=[profile(refs[i]) for i in ids]
    scores=[pair(z,r) for r in profiles]
    graph=[[Indel.normalized_distance(r[0],s[0]) for s in profiles] for r in profiles]
    return ids,scores,graph

def rank(scores,graph,rule):
    if rule in ('token','line','grams','indel'):
        j={'token':1,'line':0,'grams':2,'indel':4}[rule]
        values=[r[j] for r in scores]
    else:
        values=[r[0]+r[1]+r[2]+r[4] for r in scores]
    i=min(range(4),key=values.__getitem__)
    a,b,c,d=sorted(values)
    row=scores[i]
    margins=[]
    for col in zip(*scores):
        u,v=sorted(col)[:2]
        margins.extend([u,v-u,u/(v+1e-8)])
    near=sorted(graph[i])[1:]
    vote=sum(row[j]==min(r[j] for r in scores) for j in range(5))/5
    x=[a,b,b-a,a/(b+1e-8),c,d,vote,*row,*margins,*near,
       row[4]/(near[0]+1e-8),sum(near),float(a==b)]
    return i,x

def decision(probs,cost):
    """Columns are correct, wrong-present, missing. Reject costs one for present only."""
    if not math.isfinite(cost) or cost<1:raise ValueError('invalid loss')
    good,bad,absent=probs
    if min(probs)<0 or not math.isclose(sum(probs),1,abs_tol=1e-7):raise ValueError('invalid probabilities')
    return cost*(bad+absent)<good+bad
