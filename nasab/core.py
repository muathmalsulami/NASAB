from collections import Counter, defaultdict
from collections.abc import Mapping
from itertools import combinations
from time import perf_counter

def bits(mask):
    if type(mask) is not int or mask < 0:
        raise ValueError('mask must be a nonnegative integer')
    while mask:
        bit = mask & -mask
        yield bit.bit_length()-1
        mask ^= bit

def integer(x):
    return type(x) is int

def require(ok, why):
    if not ok:
        raise ValueError(why)

class Problem:
    """World rows are [training_index, panel_index, start, end]."""
    def __init__(self, ids, durations, worlds, k, costs=None, classes=None,
                 quotas=None, groups=None, min_groups=0, keep=(), exclude=()):
        for name, field in (('ids', ids), ('durations', durations), ('worlds', worlds),
                            ('keep', keep), ('exclude', exclude)):
            require(isinstance(field, (list, tuple)), f'{name} must be an array')
        for name, field in (('classes', classes), ('groups', groups), ('costs', costs)):
            require(field is None or isinstance(field, (list, tuple)),
                    f'{name} must be an array or null')
        require(all(isinstance(w, (list, tuple)) for w in worlds), 'worlds must contain arrays')
        require(all(isinstance(r, (list, tuple)) for w in worlds for r in w),
                'world rows must be arrays')
        self.ids = tuple(ids)
        n = self.n = len(ids)
        require(n>0 and all(type(i) is str and i for i in ids)
                and len(set(ids))==n, 'unique nonempty string IDs required')
        self.durations = tuple(durations)
        require(self.durations and all(integer(d) and d>0 for d in durations),'duration')
        require(integer(k) and 0<=k<=n,'k')
        self.k = k
        self.total = sum(self.durations)
        self.costs = tuple([1]*n if costs is None else costs)
        require(len(self.costs)==n and all(integer(c) and c>=0 for c in self.costs),'cost')
        self.classes = tuple(['all']*n if classes is None else classes)
        self.groups = tuple(ids if groups is None else groups)
        require(len(self.classes)==len(self.groups)==n and
                all(type(v) is str and v for v in self.classes+self.groups),'labels')
        require(integer(min_groups) and min_groups>=0,'min_groups')
        self.min_groups = min_groups
        require(quotas is None or isinstance(quotas, Mapping), 'quotas must be an object')
        self.quotas = {}
        for c, q in ({} if quotas is None else quotas).items():
            require(type(c) is str and c and isinstance(q, (list, tuple))
                    and len(q) == 2 and all(map(integer, q))
                    and 0 <= q[0] <= q[1], 'quota must contain two nonnegative integers')
            self.quotas[c] = tuple(q)
        self.all = (1<<n)-1
        def mask(seq):
            seq = tuple(seq)
            require(all(integer(i) and 0<=i<n for i in seq),'bad lock')
            return sum(1<<i for i in set(seq))
        self.keep,self.exclude = mask(keep),mask(exclude)
        self.cm = {c:mask(i for i,v in enumerate(self.classes) if v==c)
                   for c in self.quotas}
        self.gm = defaultdict(int)
        for i,g in enumerate(self.groups):
            self.gm[g] |= 1<<i
        self.worlds = tuple(tuple(tuple(r) for r in w) for w in worlds)
        require(self.worlds,'at least one world')
        for w in self.worlds:
            for r in w:
                require(len(r)==4 and all(map(integer,r)),'integer row')
                i,e,l,h = r
                require(0<=i<n and 0<=e<len(self.durations)
                        and 0<=l<h<=self.durations[e],'invalid span or endpoint')
        self.atoms = tuple(compile_atoms(w) for w in self.worlds)

    def key(self,d,values):
        return (max(values),sum(self.costs[i] for i in bits(d)),
                tuple(sorted(self.ids[i] for i in bits(d))))

    def possible(self,d,free):
        # Any bit outside d and free is committed to retention.
        b = self.k-d.bit_count()
        if b<0 or free.bit_count()<b:
            return False
        r = self.all ^ d
        for c,(lo,hi) in self.quotas.items():
            m = self.cm[c]
            count = (r&m).bit_count()
            if count-min(b,(free&m).bit_count())>hi:
                return False
            if count-max(0,b-(free&~m).bit_count())<lo:
                return False
        return self.min_groups<=self.n-self.k and (not self.min_groups or
                 sum(bool(r&m) for m in self.gm.values())>=self.min_groups)

def compile_atoms(rows):
    # Count multiplicities so nested intervals of the same carrier are safe.
    events = defaultdict(list)
    for i,e,l,h in rows:
        events[e].extend([(l,i,1),(h,i,-1)])
    out = Counter()
    for ev in events.values():
        active = Counter()
        prev = mask = 0
        for t,i,delta in sorted(ev):
            if mask and t>prev:
                out[mask] += t-prev
            active[i] += delta
            if active[i]:
                mask |= 1<<i
            else:
                mask &= ~(1<<i)
            prev = t
    return tuple(sorted(out.items()))

def loss(atoms,d):
    return tuple(sum(w for m,w in a if m&~d) for a in atoms)

def audit(p,d):
    """Independent sorted interval merge and full feasibility check."""
    require(integer(d) and 0<=d<=p.all,'drop mask')
    removed = set(bits(d))
    kept = set(range(p.n))-removed
    if len(removed)!=p.k or removed.intersection(bits(p.keep)) or not set(bits(p.exclude))<=removed:
        return None
    if len({p.groups[i] for i in kept})<p.min_groups:
        return None
    counts = Counter(p.classes[i] for i in kept)
    if any(not lo<=counts[c]<=hi for c,(lo,hi) in p.quotas.items()):
        return None
    result = []
    for rows in p.worlds:
        ends = Counter()
        volume = 0
        for e,l,h in sorted((e,l,h) for i,e,l,h in rows if i in kept):
            volume += max(0,h-max(l,ends[e]))
            ends[e] = max(ends[e],h)
        result.append(volume)
    return tuple(result)

def brute(p,nominal_cap=None):
    best = None
    for choice in combinations(range(p.n),p.k):
        d = sum(1<<i for i in choice)
        values = audit(p,d)
        if values is not None and (nominal_cap is None or values[0]<=nominal_cap):
            key = (max(values),sum(p.costs[i] for i in choice),
                   tuple(sorted(p.ids[i] for i in choice)))
            best = min(best,(key,d)) if best else (key,d)
    return best

def bound(p,d,free,mode='credit'):
    """Admissible lower bound on residual worst-world ticks."""
    b = p.k-d.bit_count()
    lower = 0
    pooled = Counter()
    totals = 0
    for atoms in p.atoms:
        credits = Counter()
        unavoidable = current = 0
        for mask,w in atoms:
            m = mask & ~d
            if not m:
                continue
            current += w
            size = m.bit_count()
            if m&~free or size>b:
                unavoidable += w
            elif mode=='credit':
                # Any full removal collects all pieces. Split exactly, never round down.
                q,r = divmod(w,size)
                for j,i in enumerate(bits(m)):
                    credits[i] += q+(j<r)
        lower = max(lower,unavoidable)
        if mode=='credit':
            lower = max(lower,current-sum(sorted(credits.values(),reverse=True)[:b]))
            pooled.update(credits)
            totals += current
    if mode=='credit':
        W = len(p.atoms)
        lower = max(lower,(totals-sum(sorted(pooled.values(),reverse=True)[:b])+W-1)//W)
    return lower

def solve(p,mode='credit',nodes=None,seconds=None,seed=None,nominal_cap=None):
    require(nominal_cap is None or integer(nominal_cap) and nominal_cap>=0,'nominal_cap')
    require(mode in ('credit','basic'),'unknown bound')
    require(nodes is None or integer(nodes) and nodes>=0,'nodes')
    require(seconds is None or type(seconds) in (int,float) and 0<=seconds<float('inf'),'seconds')
    start = perf_counter()
    best = None
    visits = cuts = 0
    if seed is not None:
        v = audit(p,seed)
        require(v is not None,'infeasible seed')
        require(nominal_cap is None or v[0]<=nominal_cap,'seed exceeds nominal cap')
        best = (p.key(seed,v),seed)
    impact = Counter()
    for world in p.atoms:
        for mask,w in world:
            for i in bits(mask):
                impact[i] += w
    order = sorted(range(p.n),key=lambda i:(-impact[i],p.costs[i],p.ids[i]))
    stack = [] if p.keep&p.exclude else [(p.exclude,p.all&~(p.keep|p.exclude),0)]
    while stack:
        if (nodes is not None and visits>=nodes) or (seconds is not None and perf_counter()-start>=seconds):
            break
        d,free,parent = stack.pop()
        visits += 1
        if not p.possible(d,free):
            continue
        b = p.k-d.bit_count()
        if b==0 or free.bit_count()==b:
            d |= free if b else 0
            if not p.possible(d,0):
                continue
            vals = loss(p.atoms,d)
            if nominal_cap is not None and vals[0]>nominal_cap:
                continue
            pair = p.key(d,vals),d
            if best is None or pair<best:
                best = pair
            continue
        if nominal_cap is not None:
            must = sum(w for m,w in p.atoms[0] if m&~(free|d) or (m&~d).bit_count()>b)
            if must>nominal_cap:
                cuts += 1
                continue
        lb = max(parent,bound(p,d,free,mode))
        if best:
            if lb>best[0][0]:
                cuts += 1
                continue
            if lb==best[0][0]:
                cheap = sorted(bits(free),key=lambda i:(p.costs[i],p.ids[i]))[:b]
                if p.key(d|sum(1<<i for i in cheap),(lb,))>=best[0]:
                    cuts += 1
                    continue
        bit = next(1<<i for i in order if (1<<i)&free)
        stack.extend([(d,free^bit,lb),(d|bit,free^bit,lb)])
    out = dict(nodes=visits,cuts=cuts,total_ticks=p.total,nominal_cap=nominal_cap)
    if best is None:
        return dict(out,status='UNKNOWN' if stack else 'INFEASIBLE',
                    lower=min((s[2] for s in stack),default=None))
    (value,cost,ids),d = best
    vals = audit(p,d)
    if vals is None or vals!=loss(p.atoms,d) or (nominal_cap is not None and vals[0]>nominal_cap):
        raise ArithmeticError('independent audit mismatch')
    lower = min([value]+[s[2] for s in stack])
    return dict(out,status='FEASIBLE' if stack else 'OPTIMAL',mask=d,drop=ids,
                ticks=vals,worst=value,cost=cost,lower=lower,gap=value-lower)
