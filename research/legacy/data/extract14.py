"""Frozen data broker. Audit metadata never crosses the model interface."""
from build13 import *
from nasab.structure14 import static,history_stats
from cycle13 import dataset

def heads():
    return {**load('pins12.json'),**{n:v['head'] for n,v in load(R/'more12.json').items()},**load('pins13.json'),
            **(load('pins14.json') if Path('pins14.json').exists() else {})}
def samples(which):
    return dataset(which) if which!='fresh' else load(R/'fresh14.json')

def past(hist,left,right):
    # Cut off BEFORE the oldest of the union of both paired panels.
    pos={ids[0]:j for j,(ids,_) in enumerate(hist)}
    panel=set(left['ids']+right['ids'])
    if len(panel)!=5 or left['commit']!=right['commit']:raise ValueError('unpaired')
    j=max(pos.get(k,len(hist)) for k in panel)
    if j<=pos[left['commit']]:raise ValueError('ancestry')
    before=hist[j+1:]
    if any(ids[0] in panel or ids[0]==left['commit'] for ids,_ in before):raise ValueError('leak')
    a,b=left['paths']
    return [[int(a in edits),int(b in edits),len(edits)] for ids,edits in before if len(ids)>1]

def job(task):
    warnings.simplefilter('ignore')
    root,n,rows,head=task
    p,raw=inventory(root,n,head)
    hist=history(raw)
    if any(len(raw)!=r['log_bytes'] for r in rows):raise ValueError('metadata drift')
    blobs=batch(p,sorted({k for r in rows for k in r['blobs']}))
    output=[]
    for left,right in zip(rows[::2],rows[1::2],strict=True):
        events=past(hist,left,right)
        for r in (left,right):
            b=[blobs[k] for k in r['blobs']]
            if [sha(x) for x in b]!=r['digests']:raise ValueError('changed')
            refs=[b[j:j+2] for j in range(2,10,2)]
            output.append(dict(check=sha(str(r['digests']).encode()),structure=static(b[:2],refs),past=history_stats(events)))
    return output

if __name__=='__main__':
    grp=sys.argv[2]
    base=Path(sys.argv[1])
    rows=samples(grp)
    partitions=defaultdict(list)
    for r in rows:partitions[r['repo']].append(r)
    h=heads()
    with cf.ProcessPoolExecutor(5) as pool:
        result=[r for block in pool.map(job,[(base,n,group,h[n]) for n,group in partitions.items()]) for r in block]
    assert all(q['check']==sha(str(r['digests']).encode()) for r,q in zip(rows,result,strict=True))
    save(R/(grp+'14features.json'),result)
    print(grp,len(rows),sum(q['past'][1]>0 for q in result))
