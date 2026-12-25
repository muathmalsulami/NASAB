"""Build paired observations from pinned Git DAGs. The broker alone sees ancestry."""
from build13 import *
from extract14 import heads
from augment13 import coupling
from edits13 import describe
from nasab.structure14 import static,history_stats
from nasab.generative15 import distances
import context13

def lineage(graph,v):
    seen=set()
    todo=[v]
    while todo:
        x=todo.pop()
        if x in seen:continue
        seen.add(x)
        todo.extend(graph.get(x,[]))
    return seen

def spine(graph,h):
    while h in graph:
        yield h
        if not graph[h]:break
        h=graph[h][0]

def branches(graph,h):
    side={}
    for m in spine(graph,h):
        if len(graph[m])!=2:continue
        a,b=graph[m]
        left,right=lineage(graph,a),lineage(graph,b)
        if not left&right or a in right or b in left:continue
        for q in right-left:side.setdefault(q,(m,a,b))
    return side

def inventory17(root,n,h):
    p=root/sha(n.encode())[:16]
    dag=git(p,'rev-list','--parents',h)
    graph={v:x for v,*x in (line.split() for line in dag.decode().splitlines())}
    data=git(p,'log','--topo-order','--diff-merges=first-parent','--format=commit %H %P',
             '--no-renames','--raw','--no-abbrev','-500',h)
    return p,graph,{v[0]:f for v,f in history(data)},len(data)+len(dag)+2048

def records(graph,changes,h):
    side=branches(graph,h)
    for q in sorted(set(spine(graph,h))|set(side)):
        if q not in changes or len(graph[q])!=1:continue
        paths=sorted([f for f,v in changes[q].items() if v[2]],key=lambda f:sha((q+f).encode()))[:5]
        for pair in combinations(paths,2):
            query=tuple(changes[q][f][1] for f in pair)
            refs=[]; state=query
            for x in spine(graph,q):
                if x not in changes or not graph[x]:break
                delta=[changes[x].get(f,(b,b,True)) for f,b in zip(pair,state)]
                if any(not good or b!=v for (_,b,good),v in zip(delta,state)):break
                state=tuple(a for a,b,_ in delta)
                if state!=query and state not in [v for _,v in refs]:refs.append((graph[x][0],state))
                if len(refs)==7:break
            if len(refs)>=5:yield (q,pair,query,refs,side.get(q))

def sibling_states(p,cand):
    checks=sorted({s[1]+':'+f for _,paths,_,_,s in cand if s for f in paths})
    if not checks:return {}
    raw=subprocess.run(['git','-C',str(p),'cat-file','--batch-check=%(objectname)'],
          input=('\n'.join(checks)+'\n').encode(),stdout=subprocess.PIPE,check=True).stdout
    return {k:v for k,v in zip(checks,raw.decode().splitlines(),strict=True) if re.fullmatch('[0-9a-f]{40}',v)}

def build(job):
    warnings.simplefilter('ignore')
    root,n,h=job
    p,g,ed,charge=inventory17(root,n,h)
    if charge>1450000:return []
    cand=sorted(records(g,ed,h),key=lambda r:(not r[-1],sha(str(r[:2]).encode())))[:65]
    sib=sibling_states(p,cand)
    oids={b for _,_,q,refs,s in cand for row in [q]+[v for k,v in refs] for b in row}
    blobs=batch(p,sorted(oids|set(sib.values())))
    @lru_cache(None)
    def syntax(b):
        try:return sha(structural(blobs[b]).encode())
        except (SyntaxError,ValueError,RecursionError):return None
    chosen=[];rows=[]
    for commit,paths,q,refs,side in cand:
        if any(x[0]==commit for x in chosen):continue
        if any(b not in blobs for row in [q]+[v for _,v in refs] for b in row):continue
        if any(not syntax(x) or not syntax(y) or syntax(x)==syntax(y) for x,y in zip(q,refs[0][1])):continue
        if any(not ({s.strip() for s in blobs[x].splitlines() if len(s.strip())>=10}&
                    {s.strip() for s in blobs[y].splitlines()}) for x,y in zip(q,refs[0][1])):continue
        parallel=None
        if side:
            other=tuple(sib.get(side[1]+':'+f) for f in paths)
            if all(x in blobs and syntax(x) for x in other) and other!=q and other not in [v for k,v in refs]:
                parallel=(side[1],other)
        width=3 if parallel else 4
        gap=1+int(sha(commit.encode())[:8],16)%min(3,len(refs)-width)
        oldest=refs[gap+width-1][0]
        events=[]
        for x in list(spine(g,oldest))[1:156]:
            if x not in ed:break
            events.append([int(f in ed[x]) for f in paths]+[len(ed[x])])
        pair=[]
        for missing in (0,gap):
            panel=refs[missing:missing+width]+([parallel] if parallel else [])
            keys,features,graphs=encode([blobs[b] for b in q],{k:[blobs[h] for h in v] for k,v in panel})
            used=list(q)+[b for k in keys for b in dict(panel)[k]]
            raw=[blobs[b] for b in used]
            source=[raw[i:i+2] for i in range(2,10,2)]
            a=raw[:2]
            base=charge+11*2048+sum(map(len,raw))
            pair.append(dict(repo=n,commit=commit,paths=paths,truth=None if missing else refs[0][0],parent=refs[0][0],
                side=side,parallel=bool(parallel),gap=gap,ordered=[k for k,v in refs[:gap+width]],ids=keys,
                pairs=features,graphs=graphs,blobs=used,digests=[sha(b) for b in raw],lengths=list(map(len,raw)),
                past=history_stats(events),structure=static(a,source),joint=coupling(a,source),edits=describe(a,source),
                distances=distances([a,*source]),base=base,log_bytes=charge-2048))
        if any(any(z[0] for z in r['structure']) for r in pair):continue
        chosen.append((commit,paths,q,refs+([parallel] if parallel else [])))
        rows.extend(pair)
        if len(chosen)>=10:break
    if not rows:return []
    checked(p,chosen)
    context13.worker((root,n,rows))
    for r in rows:r['total']=r['base']+r['listing']+sum(t['bytes'] for t in r['context'])
    return [r for j in range(0,len(rows),2) if max(z['total'] for z in rows[j:j+2])<=2097152 for r in rows[j:j+2]]

def pins(which):
    old={**heads(),**load('pins15.json'),**load('pins16.json')}
    if which=='fresh':
        owners={n.split('/')[0].lower() for n in old}
        return {n:h for n,h in load('pins17.json').items() if n.split('/')[0].lower() not in owners}
    # Select only repositories previously used in earlier experimental cohorts.
    from model16 import panels
    train,cal,dev=panels()
    prior=load(R/'fresh16.json')
    names={r['repo'] for r in train+cal+dev+prior}
    return {k:v for k,v in old.items() if k in names}

if __name__=='__main__':
    root=Path(sys.argv[1])
    which=sys.argv[2]
    d=pins(which)
    rows=[]
    with cf.ProcessPoolExecutor(5) as pool:
        for i,block in enumerate(pool.map(build,[(root,n,v) for n,v in sorted(d.items())])):
            rows.extend(block)
            if i%30==0:print(i,len(rows),sum(bool(r['side']) for r in rows),flush=True)
    save(R/(which+'17.json'),rows)
    print(len(d),len(rows),sum(bool(r['side']) for r in rows),sum(r['parallel'] for r in rows))
