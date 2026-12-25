"""Python text -> queryable units. No evaluation, docstrings, comments or paths in scoring."""
import ast,hashlib,re
from collections import Counter,defaultdict
from dataclasses import dataclass
from math import log,log1p,sqrt
from zlib import crc32

def sha(s):return hashlib.sha256(s.encode()).hexdigest()
def grams(seq,k):
    return zip(*(seq[i:] for i in range(k)))
def fingerprints(seq,k=8,w=5):
    h=[crc32('\x1f'.join(part).encode()) for part in grams(seq,k)]
    if not h:return set()
    return {min(h[j:j+w]) for j in range(max(1,len(h)-w+1))}
def dice(a,b):
    return 2*len(a.intersection(b))/max(1,len(a)+len(b))
def splitname(s):
    return tuple(v.lower() for v in re.findall(r'[A-Z]+(?=[A-Z][a-z]|$)|[A-Z]?[a-z]+|[0-9]+',s))
def signature(node):
    raw=[]
    shape=[]
    alpha=[]
    names={}
    def emit(n):
        if isinstance(n,ast.Expr) and isinstance(n.value,ast.Constant) and isinstance(n.value.value,str):return
        v=type(n).__name__
        s=None
        if isinstance(n,ast.Name):s=n.id
        elif isinstance(n,ast.Attribute):s=n.attr
        elif isinstance(n,ast.arg):s=n.arg
        elif isinstance(n,(ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)):s=n.name
        elif isinstance(n,ast.keyword):s=n.arg
        elif isinstance(n,ast.Constant):
            v+=':'+type(n.value).__name__
            if isinstance(n.value,(int,float,bool)):v+=':'+str(n.value)
        if isinstance(n,(ast.Load,ast.Store,ast.Del)):return
        raw.append(v if not s else v+'='+s)
        shape.append(v)
        alpha.append(v if not s else v+'='+str(names.setdefault(s,len(names))))
        for field,x in ast.iter_fields(n):
            if field in ('decorator_list','type_comment'):continue
            if isinstance(x,ast.AST):emit(x)
            elif isinstance(x,list):
                for child in x:
                    if isinstance(child,ast.AST):emit(child)
        if not isinstance(n,(ast.Name,ast.Constant,ast.operator,ast.unaryop,ast.cmpop,ast.boolop)):
            raw.append(')')
            shape.append(')')
            alpha.append(')')
    emit(node)
    return tuple(raw),tuple(alpha),tuple(shape)

@dataclass
class Unit:
    uid:str
    file:str
    kind:str
    name:str
    parent:str
    raw:tuple
    alpha:tuple
    shape:tuple

def extract(text):
    tree=ast.parse(text)
    entries=[]
    def walk(body,parent):
        for node in body:
            if isinstance(node,(ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)):
                cls=isinstance(node,ast.ClassDef)
                kind='class' if cls else ('method' if parent else 'function')
                q=(parent+'.' if parent else '')+node.name
                raw,alpha,shape=signature(node)
                if len(raw)>=18:
                    entries.append((q,node,kind,parent,raw,alpha,shape))
                if cls:walk(node.body,q)
    walk(tree.body,'')
    file=sha('\n'.join(' '.join(e[4]) for e in entries))
    units=[]
    counts=Counter(e[0] for e in entries)
    for i,(q,node,kind,parent,raw,alpha,shape) in enumerate(entries):
        if counts[q]!=1:continue
        u=Unit(sha(file+'#'+str(i)),file,kind,node.name,parent,raw,alpha,shape)
        units.append((q,node,u))
    return units

def summarize(units):
    # Cross-file references to symbols, without looking at imports or comments.
    refs=defaultdict(set)
    for u in units:
        for v in u.raw:
            if v.startswith(('Name=','Attribute=')):refs[v.split('=',1)[1]].add(u.file)
    for u in units:
        u.central=log1p(len(refs[u.parent.split('.')[0] if u.parent else u.name]-{u.file}))
        u.words=Counter(u.raw)
        u.shingles={crc32('\x1f'.join(g).encode()) for g in grams(u.raw,4)}
        u.skeleton=fingerprints(u.shape)
        u.renamed=fingerprints(u.alpha)
        u.keys={v.split('=',1)[1] for v in u.words if '=' in v}

