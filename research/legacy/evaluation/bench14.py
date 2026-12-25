from pairwise13 import *
from refine14 import evidence_rows,trials,refinements
import math,json
LOCK=['PLAN13.md','bench13.py','build13.py','augment13.py','edits13.py','context13.py','develop13.py','cycle13.py',
      'pairwise13.py','nasab/multi13.py','nasab/risk12.py','bench12.py','cases12.py','deps12.json','pins13.json',
      'results/dev13.json','results/hold13.json','results/devContext13.json','results/holdContext13.json']
LOCK+=['PLAN14.md','bench14.py','pilot14.py','refine14.py','extract14.py','fresh14.py','git14.py','fresh14.txt',
       'nasab/structure14.py','nasab/evolve14.py','results/dev14features.json','results/hold14features.json',
       'results/pilot14.csv','results/refine14.csv','bench13.py']
PRIMARY='both_paired'
COSTS=(2,5,10)
def policies(a,b,t):
    yield from trials(a,b,t,COSTS)
    yield from refinements(a,b,t,COSTS)
    yield from grid(a,b,t,COSTS)
    for mode in ('joint','mean','context','sites_full'):
        pred,s=contrast(a,b,t,mode)
        for cost in COSTS:
            accept=s>cost
            stats,per=report(t,pred,accept,cost)
            yield dict(model=mode+'_pairwise',cost=cost,threshold=cost,feasible='',**stats),per,pred,accept,s
    pred=[r['ids'][features(r,'mean')[0]] for r in t]
    for m in ['review','mandatory']:
        for cost in COSTS:
            accept=np.full(len(t),m=='mandatory')
            stats,per=report(t,pred,accept,cost)
            yield dict(model=m,cost=cost,threshold='',feasible='',**stats),per,pred,accept,None

def diagnostic(rows,selected,s,count):
    order=sorted(range(len(rows)),key=lambda j:(-s[j],sha(str(rows[j]['digests']).encode())))
    good=np.cumsum([int(rows[j]['truth']==selected[j]) for j in order])
    error=1-good/np.arange(1,len(rows)+1)
    sens=good/sum(r['truth'] is not None for r in rows)
    valid=np.array([s[j]>0 and (k+1==len(rows) or s[j]>s[order[k+1]]) for k,j in enumerate(order)])
    ok=valid&(error<=.1+1e-10)
    high=valid&(sens>=.35)
    return dict(matched=count,matched_wrong=int(count-good[count-1]) if count else '',
                best_recall_at_ten=float(max(sens[ok],default=0)),
                best_error_at_floor=float(min(error[high],default=1)))
def run(group):
    a,b,c=split(evidence_rows('dev'))
    t=evidence_rows(group)
    if group=='fresh':
        previous=dataset('hold')+a+b+c
        old={h for r in previous for h in r['digests']}
        conflicts={r['repo'] for r in t if old.intersection(r['digests'])}
        t=[r for r in t if r['repo'] not in conflicts]
        assert not {r['repo'].split('/')[0].lower() for r in previous}&{r['repo'].split('/')[0].lower() for r in t}
        print('overlap exclusions',sorted(conflicts))
    print(group,len(t),len(set(r['repo'] for r in t)),flush=True)
    seen=set()
    owners=set()
    for subset in [a,b,c,t]:
        h={x for r in subset for x in r['digests']}
        org={r['repo'].split('/')[0].lower() for r in subset}
        assert not seen&h and not owners&org
        seen.update(h)
        owners.update(org)
    assert max(r['total'] for r in t)<=2097152
    out=list(policies(a,b,t))
    table=[]
    project=[]
    ledger=[]
    scans=[]
    count=next(v[0]['issued'] for v in out if v[0]['cost']==5 and v[0]['model']==PRIMARY)
    for r,per,pred,accepted,s in out:
        m=r['model']
        if not r['issued']:r['error']=''
        table.append(r)
        project.extend(dict(model=m,cost=r['cost'],repo=n,loss=v) for n,v in per.items())
        if r['cost']==5 and s is not None:
            scans.append(dict(model=m,**diagnostic(t,pred,s,count)))
        for j,(row,i,yes) in enumerate(zip(t,pred,accepted,strict=True)):
            if r['cost']!=5 and m!=PRIMARY:continue
            ledger.append(dict(model=m,cost=r['cost'],repo=row['repo'],commit=row['commit'],missing=int(row['truth'] is None),
                proposal=i if yes else '',loss=(r['cost']*int(i!=row['truth']) if yes else int(row['truth'] is not None)),
                base=row['base'],total=row['total'],score=float(s[j]) if s is not None else ''))
    write(group+'_compare14.csv',table)
    write(group+'_project14.csv',project)
    write(group+'_decisions14.csv',ledger)
    write(group+'_frontier14.csv',scans)
    costs={r['model']:per for r,per,*_ in out if r['cost']==5}
    pairs=[]
    for m,vs in costs.items():
        if m==PRIMARY:continue
        diffs=np.array([round(vs[n]-costs[PRIMARY][n],12) for n in sorted(vs)])
        w=int(sum(diffs>0))
        l=int(sum(diffs<0))
        p=sum(math.comb(w+l,j) for j in range(w,w+l+1))/2**(w+l)
        boot=np.random.default_rng(13).choice(diffs,size=(10000,len(vs))).mean(axis=1)
        pairs.append(dict(control=m,gain=diffs.mean(),wins=w,losses=l,low=np.quantile(boot,.025),high=np.quantile(boot,.975),p=p))
    adj=0
    for j,r in enumerate(sorted(pairs,key=lambda r:r['p'])):
        adj=max(adj,min(1,r['p']*(len(pairs)-j)))
        r['holm']=adj
    write(group+'_paired14.csv',pairs)
    primary=next(r for r in table if r['cost']==5 and r['model']==PRIMARY)
    gate=primary['issued'] and primary['error']<=.10 and primary['recall']>=.35 and all(
        q['gain']>.01 and q['low']>0 and q['holm']<.05 for q in pairs)
    print('gate',gate,primary)
    print('charge',mean(r['base'] for r in t),mean(r['total'] for r in t))
if __name__=='__main__':
    group=sys.argv[1]
    if group not in ('hold','fresh'):raise ValueError(group)
    if group=='fresh':LOCK+=['pins14.json','results/fresh14.json','results/fresh14features.json','results/hold_lock14.json']
    path=R/(group+'_lock14.json')
    lock={s:sha(Path(s).read_bytes()) for s in LOCK}
    if '--lock' in sys.argv:
        with path.open('x') as f:json.dump(lock,f,indent=2)
    else:
        if lock!=load(path):raise ValueError('lock mismatch')
        run(group)
