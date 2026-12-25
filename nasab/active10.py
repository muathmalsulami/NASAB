"""Finite, costed file selection. Only public reference rows enter the planner."""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import permutations
from math import log2

FEE = 2048
METHODS = ('main','fixed','cheap','entropy','gini','minimax','isolates','confirm',
           'static3','identify3','look2','uniform3','nasab')
def cost(cell):
    return FEE + cell[1]

def groups(ref, ids, f):
    g = defaultdict(list)
    for i in ids:
        g[ref[i][f][0]].append(i)
    return tuple(tuple(v) for v in g.values())

class Planner:
    def __init__(self, ref, menu):
        self.ref = ref
        self.menu = tuple(menu)
        n = len(ref)
        # Smoothed pair disagreements estimate which files change between versions.
        self.w = {}
        for f in ('@', *menu):
            sizes = Counter(row[f][0] for row in ref.values())
            self.w[f] = 1 + n*n - sum(x*x for x in sizes.values())
        self.total = sum(self.w.values())

    def choose(self, ids, left, budget, steps, method):
        ref = self.ref
        def price(g, f):
            return max(cost(ref[i][f]) for i in g)
        def leaf(g, remaining):
            if len(g)!=1:
                return 0
            if method=='identify3':
                return self.total
            if method=='uniform3':return 1 + len(self.menu)-len(remaining)
            return self.total - sum(self.w[f] for f in remaining)

        @lru_cache(None)
        def solve(g, remaining, b, depth, order=None):
            best = (leaf(g,remaining),0,None)
            if not depth or not g:
                return best
            for f in (remaining if order is None else order[:1]):
                if price(g,f)>b:
                    continue
                rest = tuple(x for x in remaining if x!=f)
                score = expense = 0
                for branch in groups(ref,g,f):
                    c = price(branch,f)
                    v,e,_ = solve(branch,rest,b-c,depth-1,None if order is None else order[1:])
                    score += v
                    expense += e - c*len(branch)
                if (score,expense)>best[:2]:
                    best = score,expense,f
            return best

        if method in ('nasab','identify3','look2','uniform3'):
            return solve(ids,left,budget,min(2,steps) if method=='look2' else steps)[2]
        if method=='static3':
            # Frozen order, branch-dependent stopping. No replanning.
            best = (0,0,())
            for order in permutations(left,min(steps,len(left))):
                v,e,f = solve(ids,left,budget,steps,order)
                if (v,e)>best[:2]:
                    best = v,e,order if f else ()
            return best[2]
        if method not in METHODS:
            raise ValueError(method)
        if method=='main' or (len(ids)==1 and method not in ('confirm','fixed')):
            return None
        options = {}
        n = len(ids)
        for f in left:
            if price(ids,f)>budget:
                continue
            sizes = list(map(len,groups(ref,ids,f)))
            if method=='fixed':
                return f
            mean = sum(cost(ref[i][f]) for i in ids)/n
            entropy = sum(x/n*log2(n/x) for x in sizes)
            if len(sizes)==1 and method!='confirm':
                continue
            v = {'cheap':1,'entropy':entropy,'gini':1-sum((x/n)**2 for x in sizes),
                 'minimax':n-max(sizes),'isolates':sizes.count(1),
                 'confirm':entropy if n>1 else self.w[f]}[method]
            options[f] = v/mean,entropy/mean,-mean
        return max(options,key=options.get,default=None)

def detect(ref, menu, fetch, budget, method='nasab', steps=3):
    """fetch(path, payload_limit) returns (digest or None, bytes read).
    The mandatory anchor is billed separately. None means incomplete."""
    if not ref or len(menu)!=len(set(menu)) or '@' in menu or budget<0 or not 0<=steps<=3:
        raise ValueError('invalid panel')
    plan = Planner(ref,menu)
    trace = []
    ids = tuple(sorted(ref))
    left = tuple(menu)
    order = None
    f = '@'
    while f is not None:
        limit = None if f=='@' else budget-FEE
        key,size = fetch(f,limit)
        if size<0 or (limit is not None and not 0<=size<=limit):
            raise ValueError('unbounded response')
        if f!='@':
            budget -= size+FEE
            steps -= 1
            left = tuple(x for x in left if x!=f)
        ids = tuple(i for i in ids if key is not None and ref[i][f][0]==key)
        trace.append((f,size,len(ids),'cut' if key is None else 'absent' if key=='-' else 'ok'))
        if not ids or not steps or not left or budget<=FEE:
            break
        if method=='static3':
            if order is None:
                order = plan.choose(ids,left,budget,steps,method)
            if not order or max(cost(ref[i][order[0]]) for i in ids)>budget:
                break
            # Stop when no affordable prefix can give a singleton.
            if len(ids)>1 and not any(len(g)==1 for g in
                _partition(ref,ids,order,budget)):
                break
            f,order = order[0],order[1:]
        else:
            f = plan.choose(ids,left,budget,steps,method)
    return (ids[0] if len(ids)==1 and any(t[3]=='ok' for t in trace) else None), trace

def _partition(ref, ids, order, b):
    if not order or max(cost(ref[i][order[0]]) for i in ids)>b:
        yield ids
        return
    for g in groups(ref,ids,order[0]):
        yield from _partition(ref,g,order[1:],b-max(cost(ref[i][order[0]]) for i in g))

