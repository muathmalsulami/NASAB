"""Expand equivalence classes and measure cross-file reuse, never using source paths."""
from .search import *
EXTRA='cluster_mass shared_units bridge_count bridge_rate file_popularity symbol_popularity sibling_support short_parent short_name source_size prefix_match anchor_root'.split()
def enhance(units,old):
    index={u.uid:u for u in units}
    if set(old)!=set(index):raise ValueError('mismatched candidate inventory')
    if not all(hasattr(u,'words') for u in units):summarize(units)
    sets=defaultdict(set)
    files=Counter(u.file for u in units)
    lengths=defaultdict(list)
    df=defaultdict(Counter)
    symbols=defaultdict(set)
    for u in units:
        lengths[u.kind].append(len(u.raw))
        df[u.kind].update(u.words.keys())
        key=(u.kind,u.alpha)
        sets[key].add(u.uid)
        for name in u.keys:
            symbols[name].add(u.file)
    means={k:sum(v)/len(v) for k,v in lengths.items()}
    def bm(u,v):
        if u.raw==v.raw:return 1.
        norm=1.5*(.25+.75*len(v.raw)/means[v.kind])
        n=len(lengths[u.kind])
        return sum(log((n+1)/(df[u.kind][x]+.5))*v.words[x]*2.5/(v.words[x]+norm) for x in u.words if x in v.words)
    def newpair(u,v):
        return [bm(u,v) if u.raw==v.raw else bm(u,v)/max(bm(u,u),1e-9),
                dice(u.shingles,v.shingles),1.,1.,1.,dice(u.keys,v.keys),lcs(u.raw,v.raw),1.,1.,u.raw==v.raw,1.,
                u.name==v.name,dice(set(splitname(u.name)),set(splitname(v.name))),
                bool(u.parent and u.parent==v.parent),dice(set(splitname(u.parent)),set(splitname(v.parent))),
                v.central,u.central,v.central-u.central,0,0,0,0,0,u.kind=='class',u.kind=='method']
    reuse=Counter();mass=Counter();siblings=Counter();bridges=defaultdict(set)
    for cl in sets.values():
        fs=sorted({index[k].file for k in cl})
        if len(fs)<2:continue
        for f in fs:
            reuse[f]+=1
            mass[f]+=log(len(fs))
            for g in fs:
                if f!=g:
                    siblings[f,g]+=1
                    bridges[f].add(g)
    votes=Counter();support=Counter();donor=Counter()
    for u in units:
        c,f=old[u.uid]
        near={k for k,x in zip(c,f) if max(x[1],x[2])>=.8}
        near.update(k for k in sets[u.kind,u.alpha] if index[k].file!=u.file)
        votes.update(near)
        for g in {index[v].file for v in near}:
            support[u.file,g]+=1
            donor[g]+=1
    for u in units:
        c,f=old[u.uid]
        pairs=dict(zip(c,f))
        for uid in sets[u.kind,u.alpha]:
            if uid not in pairs and index[uid].file!=u.file:pairs[uid]=newpair(u,index[uid])
        ids=sorted(pairs)
        features=[]
        for v in (index[k] for k in ids):
            a=list(pairs[v.uid])
            sup=support[u.file,v.file]-int(max(a[1],a[2])>=.8)
            a[18:23]=[log1p(sup),sup/files[v.file],log1p(votes[v.uid]),log1p(votes[u.uid]),log1p(donor[v.file]/files[v.file])]
            g=v.file
            parent=v.parent.split('.')[0] if v.parent else v.name
            target=u.parent.split('.')[0] if u.parent else u.name
            s,t=splitname(parent),splitname(target)
            a.extend([log1p(mass[g]),log1p(reuse[g]),log1p(len(bridges[g])),log1p(len(bridges[g])/files[g]),
                      log1p(donor[g]),log1p(len(symbols[parent])),log1p(siblings[u.file,g]-int(a[10])),
                      -log1p(len(parent)),-log1p(len(v.name)),log1p(files[g]),int(bool(s) and t[:len(s)]==s),
                      int(parent!=target and parent.lower() in target.lower())])
            features.append(a)
        yield u.uid,(ids,np.array(features).reshape(-1,len(FEATURES)+len(EXTRA)))
