from style44 import batch,sha,Path,Levenshtein,lru_cache,np,log1p,Counter,IGNORE
import ast,warnings
warnings.simplefilter('ignore',category=SyntaxWarning)
DEFS=(ast.Module,ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)
GROUPS=[set(s.split()) for s in ('ClassDef FunctionDef AsyncFunctionDef arg arguments','Name Attribute keyword alias','Import ImportFrom','Assign AnnAssign AugAssign','Call','Return Yield YieldFrom Await','BinOp UnaryOp BoolOp Compare','If IfExp For While With Match','Try ExceptHandler Raise Assert','Constant','List Tuple Dict Set ListComp DictComp GeneratorExp','Subscript Slice','Load Store')]
@lru_cache(280)
def flatten49(raw):
    lines=raw.splitlines()
    tree=ast.parse(raw.decode('utf-8-sig'))
    tokens=[];locs=[]
    def walk(t,scope,statement,lineno,context):
        name=type(t).__name__
        line=getattr(t,'lineno',lineno)-1 if hasattr(t,'lineno') else lineno
        if isinstance(t,DEFS):scope=getattr(t,'name','')
        if isinstance(t,ast.stmt):statement=name
        attrs=[]
        children=[]
        for k,v in ast.iter_fields(t):
            if isinstance(v,ast.AST):children.append((k,v))
            elif isinstance(v,list):
                for j,p in enumerate(v):
                    if isinstance(t,DEFS) and k=='body' and j==0 and isinstance(p,ast.Expr) and isinstance(p.value,ast.Constant) and isinstance(p.value.value,str):continue
                    if isinstance(p,ast.AST):children.append((k,p))
                    else:attrs.append((k,str(p)))
            elif v is not None:attrs.append((k,str(v)))
        tokens.append((name,tuple(attrs)))
        locs.append((line,context,scope,statement))
        for k,ch in children:walk(ch,scope,statement,line,(name,k))
    walk(tree,'','',0,('',''))
    return lines,tokens,locs
@lru_cache(480)
def signatures49(a,b):
    src,l,p=flatten49(a);dst,r,q=flatten49(b)
    runs=[];prev=None
    for op in Levenshtein.editops(src,dst):
        if prev is None or max(op.src_pos-prev.src_pos,op.dest_pos-prev.dest_pos)>2:runs.append([])
        runs[-1].append(op);prev=op
    runs=sorted(runs,key=len,reverse=True)[:12]
    maps=[{},{}]
    for j,run in enumerate(runs):
        for op,u,v in run:
            if op!='insert':maps[0][u]=j
            if op!='delete':maps[1][v]=j
    entries=[(Counter(),[set() for _ in range(8)],s) for s in runs]
    edits=Levenshtein.editops(l,r)
    for op,u,v in edits:
        ix=maps[0].get(p[u][0]) if op!='insert' else None
        if ix is None and op!='delete':ix=maps[1].get(q[v][0])
        if ix is None:continue
        counts,sets,_=entries[ix]
        counts[op]+=1
        x=l[u] if op!='insert' else ('',())
        y=r[v] if op!='delete' else ('',())
        sets[0].add((x,y));sets[1].add((x[0],y[0]))
        if op=='replace':
            counts['rename']+=x[0]==y[0]
            sets[2].add((x[1],y[1]))
        for sign,(node,k,loc) in enumerate(((x,u,p),(y,v,q))):
            if not node[0]:continue
            _,context,owner,stm=loc[k]
            counts[node[0]]+=1
            sets[3].add((sign,context,node[0]))
            sets[4].add((sign,stm))
            if owner:sets[5].add(owner)
            for key,term in node[1]:
                if len(term)>1 and term.encode('utf8','surrogatepass') not in IGNORE:
                    sets[6].add((sign,term));sets[7].add(term)
    return entries,len(edits)
def describe49(old,new):
    views=[signatures49(a,b) for a,b in zip(old,new)]
    bags=[[Counter(v for c,g,s in h for v in g[j]) for j in range(8)] for h,n in views]
    data=[]
    for i,(entries,n) in enumerate(views):
        for c,g,s in entries:
            mass=c['insert']+c['delete']+c['replace']
            row=[n==0,mass==0,log1p(n),log1p(mass),mass/max(1,n),log1p(mass/len(s))]
            row+=[log1p(c[t]) for t in ('insert','delete','replace','rename')]
            row+=[log1p(sum(c[t] for t in kinds)) for kinds in GROUPS]
            row+=[log1p(len(g[5]&bags[1-i][7].keys())),log1p(len(g[7]&bags[1-i][5].keys()))]
            for j,terms in enumerate(g):
                hit=sum(t in bags[1-i][j] for t in terms)
                single=sum(bags[i][j][t]==1 and t not in bags[1-i][j] for t in terms)
                row.extend([log1p(len(terms)),log1p(hit),log1p(single),hit/max(1,len(terms))])
            data.append([i,*row])
    return np.asarray(data,np.float16).reshape(-1,58)
def work(job):
    n,rows=job
    raw=batch(Path('../../work/git12')/sha(n.encode())[:16],sorted({b for i,ids in rows for b in ids}))
    result=[]
    for i,ids in rows:
        blobs=[raw[h] for h in ids]
        result.append((i,describe49(blobs[2:4],blobs[:2])))
    return result

