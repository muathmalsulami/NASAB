"""No path, ordering, Git or revision labels. Static approximations, not resolved calls."""
import ast,math
from collections import Counter
from functools import lru_cache
from statistics import mean

DEFS=(ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)
@lru_cache(maxsize=320)
def graph(b):
    try:tree=ast.parse(b.decode('utf-8-sig'))
    except (UnicodeError,SyntaxError,ValueError,RecursionError):return None
    paths=Counter()
    calls=Counter()
    definitions={}
    names=Counter()
    signatures=set()
    pending=[(tree,'module',())]
    while pending:
        node,owner,prefix=pending.pop()
        if isinstance(node,DEFS):
            owner=owner+'.'+node.name
            args=getattr(node,'args',None)
            arity=len(args.args)+len(args.posonlyargs) if args else -1
            signatures.add((owner,arity))
            definitions[owner]=ast.dump(node)
        typ=type(node).__name__
        curr=prefix[-2:]+(typ,)
        paths[curr]+=1
        if isinstance(node,ast.Call):
            target=getattr(node.func,'id',getattr(node.func,'attr',''))
            if target:calls[owner,target,len(node.args)]+=1
        if isinstance(node,ast.Name):names[owner,node.id]+=1
        elif isinstance(node,ast.Attribute):names[owner,node.attr]+=1
        pending.extend((ch,owner,curr) for ch in ast.iter_child_nodes(node))
    return paths,calls,definitions,names,signatures

def distance(x,y):
    return 1-2*sum((x&y).values())/max(1,sum(x.values())+sum(y.values())) if x or y else 0.

def static(query,refs):
    q=list(map(graph,query))
    answer=[]
    for pair in refs:
        g=list(map(graph,pair))
        if None in q+g:
            answer.append([1]+[0.]*21)
            continue
        vectors=[]
        edits=[]
        for a,b in zip(q,g):
            touched={n.split('.')[-1] for n in a[2].keys()|b[2].keys() if a[2].get(n)!=b[2].get(n)}
            names={n for who,n in (a[3]-b[3])+(b[3]-a[3])}
            calls={n for who,n,k in (a[1]-b[1])+(b[1]-a[1])}
            edits.append((touched,names,calls))
            vectors.append([distance(a[0],b[0]),distance(a[1],b[1]),distance(a[3],b[3]),
                math.log1p(len(touched)),len(touched)/max(1,len(a[2].keys()|b[2].keys())),
                math.log1p(len(a[4]^b[4])),math.log1p(len(names)),math.log1p(len(calls))])
        x,y=edits
        bridges=[len(x[0]&y[1])+len(x[1]&y[0]),len(x[0]&y[2])+len(x[2]&y[0]),
                 len(x[1]&y[1]),len(x[2]&y[2]),len(x[0]&y[0])]
        answer.append([0]+[op(v) for op in (min,max) for v in zip(*vectors)]+list(map(math.log1p,bridges)))
    return answer

def history_stats(events):
    # One row per older commit. Each is [touch A, touch B, number of changed Python paths].
    n=len(events)
    count=[sum(bool(row[k]) for row in events) for k in range(2)]
    both=sum(a and b for a,b,_ in events)
    total=sum(count)-both
    sizes=[v for a,b,v in events if a or b]
    return [math.log1p(n),math.log1p(total),min(count)/max(n,1),max(count)/max(n,1),
        (both+1)/(total+2),(both+1)/(min(count)+2),math.log1p(mean(sizes) if sizes else 0),
        sum(v==1 for v in sizes)/max(1,total),sum(v>=5 for v in sizes)/max(1,total)]
