from nasab.fragment30 import scope,IGNORE
from rapidfuzz.distance import Levenshtein
from collections import Counter
from math import log1p
from functools import lru_cache
from cases12 import batch,sha,Path
import re,numpy as np
TOK=re.compile(rb'\w+|[^\w\s]')
groups=[set(t.split()) for t in (b'def class async lambda',b'from import',b'raise except assert try finally',b'if elif else and or not is',b'for in while continue break',b'return yield await with',b'self cls super',b'None True False',b'int list str Optional Union dict float bool Any',b'print log logger logging warning',b'( ) ,',b'[ ] { }',b'= : .',b'#',b'"',b"'",b'+ - * / %',b'@ | < > !')]
@lru_cache(2048)
def extract(src,dst):
    a,ua=scope(src);b,ub=scope(dst)
    runs=[];last=None
    for op in Levenshtein.editops(a,b):
        if not last or max(op.src_pos-last.src_pos,op.dest_pos-last.dest_pos)>2:runs.append([])
        runs[-1].append(op);last=op
    out=[]
    for run in sorted(runs,key=len,reverse=True)[:12]:
        r=run[0].src_pos
        keys=[set() for _ in range(7)]
        stats=Counter();sides=[Counter(),Counter()]
        for op in run[:100]:
            i,j=op.src_pos,op.dest_pos
            l=a[i] if op.tag!='insert' else b''
            m=b[j] if op.tag!='delete' else b''
            for owner in [ua[i] if l else None,ub[j] if m else None]:
                if owner:keys[4].add(owner)
            stats[op.tag]+=1
            stats['ws']+=l.strip()==m.strip()
            stats['comment']+=l.strip().startswith(b'#') or m.strip().startswith(b'#')
            stats['empty']+=not (l+m).strip()
            stats['indent']+=abs(len(l)-len(l.lstrip())-len(m)+len(m.lstrip()))
            stats['bytes']+=len(l)+len(m)
            left,right=[TOK.findall(v[:2000]) for v in (l,m)]
            if left==right:stats['same']+=1
            keys[3].add((l.strip(),m.strip()))
            for tag,u,v,y,z in Levenshtein.opcodes(left,right):
                if tag=='equal':continue
                diff=left[u:v],right[y:z]
                keys[2].add(tuple(map(tuple,diff)))
                for sign,part in enumerate(diff):
                    sides[sign].update(part)
                    for t in part:
                        if len(t)>1 and t not in IGNORE:
                            keys[0].add((sign,t));keys[1].add(t)
                            keys[5].update(w.lower() for w in re.findall(rb'[A-Z]?[a-z]{2,}|[A-Z]{2,}',t))
            keys[6].update(t for t in left+right if len(t)>2 and t not in IGNORE)
        adjacent=[abs(r-o[0].src_pos) for o in runs if o is not run]
        f=[log1p(t) for t in (len(run),len(runs),len(a),r,min(adjacent,default=0),max(adjacent,default=0))]
        f+=[r/max(1,len(a)),len(run)/max(1,sum(map(len,runs)))]
        f+=[log1p(stats[k]) for k in ('ws','same','comment','empty','insert','delete','replace','indent','bytes')]
        for s in sides:
            f+=[log1p(t) for t in (s.total(),len(s),sum(v for k,v in s.items() if k.isdigit()),sum(v for k,v in s.items() if b'_' in k))]
            f+=[log1p(sum(s[t] for t in g)) for g in groups]
        out.append((f,keys,run))
    return out

def describe(old,new,mid=None):
    parts=[extract(l,m) for l,m in zip(old,new)]
    vocab=[[Counter(t for _,keys,_ in h for t in keys[k]) for k in range(7)] for h in parts]
    out=[]
    for i,h in enumerate(parts):
        if mid:
            deleted={s for op,s,t in Levenshtein.editops(old[i].splitlines(),mid[i].splitlines()) if op!='insert'}
            added={t for op,s,t in Levenshtein.editops(mid[i].splitlines(),new[i].splitlines()) if op!='delete'}
        for f,keys,run in h:
            vec=f.copy()
            for j,terms in enumerate(keys):
                own=vocab[i][j];across=vocab[1-i][j]
                hit=sum(v in across for v in terms)
                free=sum(own[v]==1 and v not in across for v in terms)
                vec.extend([log1p(len(terms)),log1p(hit),log1p(free),hit/max(1,len(terms)),free/max(1,len(terms))])
            vec.extend([log1p(len(keys[4]&vocab[1-i][6].keys())),log1p(len(keys[6]&vocab[1-i][4].keys()))])
            votes=[]
            if mid:
                votes=[s in deleted for op,s,t in run if op!='insert']+[t not in added for op,s,t in run if op!='delete']
            out.append([i,sum(votes)/len(votes) if votes else -1,*vec])
    return np.array(out,np.float16).reshape(-1,100)
def work(job):
    n,rows=job
    raw=batch(Path('../../work/git12')/sha(n.encode())[:16],sorted({b for i,ids in rows for b in ids}))
    result=[]
    for i,ids in rows:
        blobs=[raw[h] for h in ids]
        result.append((i,describe(blobs[2:4],blobs[:2],blobs[4:])))
    return result

