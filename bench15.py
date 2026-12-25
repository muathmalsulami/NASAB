import csv,json,math,sys
from combine15 import *
from bench14 import policies,LOCK as PREVIOUS
from fetch09 import Path
LOCK=PREVIOUS+['PLAN15.md','bench15.py','combine15.py','refine15.py','pilot15.py','data15.py','prepare15.py',
    'git15.py','fresh15.txt','pins15.json','nasab/generative15.py','nasab/posterior15.py',
    'results/devSketch15.json','results/holdSketch15.json','results/freshSketch15.json',
    'results/hold14features.json','results/fresh14features.json','results/fresh14.json','results/fresh15.json',
    'results/pilot15.csv','results/refine15.csv','results/combined15.csv']
PRIMARY='combined'
def ablate(model):
    p=model['discriminative']
    v=(p[:,4]+model['separate'][:,4])/2
    return np.column_stack([p[:,:4]/p[:,:4].sum(axis=1,keepdims=True)*(1-v[:,None]),v])

def inference(scores,losses):
    tables=[]
    for metric,groups in [('nll',scores),('loss',losses)]:
        for name,g in groups.items():
            if name==PRIMARY:continue
            d=np.array([round(g[n]-groups[PRIMARY][n],12) for n in sorted(g)])
            boot=np.random.default_rng(15).choice(d,size=(10000,len(d))).mean(axis=1)
            w=int(sum(d>0));l=int(sum(d<0))
            sign=sum(math.comb(w+l,i) for i in range(w,w+l+1))/2**(w+l)
            tables.append(dict(metric=metric,control=name,gain=d.mean(),wins=w,losses=l,
                low=np.quantile(boot,.025),high=np.quantile(boot,.975),p=sign))
    adj=0
    for i,r in enumerate(sorted(tables,key=lambda x:x['p'])):
        adj=max(adj,min(1,(len(tables)-i)*r['p']))
        r['holm']=adj
    write('paired15.csv',tables)
    return all(r['gain']>.01 and r['low']>0 and r['holm']<.05 for r in tables)

def run():
    a,b,c=datasets(True)
    print('sizes',[(len(g),len(set(r['repo'] for r in g))) for g in (a,b,c)],flush=True)
    assert max(r['total'] for r in c)<=2097152
    model=methods(a,b,c)
    model['no_generator']=ablate(model)
    model['prior']=np.tile([.125]*4+[.5],(len(c),1))
    summaries=[];prob=[];projects=[];decisions=[];losses={};scores={};cal=[]
    y=target(c)
    for name,p in model.items():
        for cost in (2,5,10):
            r,groups,per,ids,yes=evaluate(c,p,cost)
            decisions.append(dict(model=name,cost=cost,**{k:v for k,v in r.items() if k in ('loss','issued','wrong','error','recall','missing_false')}))
            if cost!=5:continue
            summaries.append(dict(model=name,**r))
            scores[name]={n:v['nll'] for n,v in groups.items()}
            losses[name]=per
            projects.extend(dict(model=name,repo=n,loss=per[n],**v) for n,v in groups.items())
            for j,row in enumerate(c):
                prob.append(dict(model=name,repo=row['repo'],commit=row['commit'],truth=row['truth'] or '',
                    ids='|'.join(row['ids']),**{'p'+str(z+1):float(p[j,z]) for z in range(4)},
                    absent=float(p[j,4]),proposal=ids[j] if yes[j] else '',charge=row['total']))
            for bucket in range(10):
                mask=np.minimum(9,(p[:,4]*10).astype(int))==bucket
                if mask.any():cal.append(dict(model=name,bucket=bucket/10,n=int(sum(mask)),
                    predicted=p[mask,4].mean(),observed=(y[mask]==4).mean()))
    write('scores15.csv',summaries)
    write('probabilities15.csv',prob)
    write('project15.csv',projects)
    write('calibration15.csv',cal)
    print('scored probabilities',flush=True)
    for r,per,*_ in policies(a,b,c):
        m='legacy_'+r['model']
        if r['cost']==5:losses[m]=per
        decisions.append(dict(model=m,cost=r['cost'],**{k:r[k] for k in ('loss','issued','wrong','error','recall','missing_false')}))
        if not r['issued']:decisions[-1]['error']=''
    write('decisions15.csv',decisions)
    main=next(r for r in summaries if r['model']==PRIMARY)
    gate=inference(scores,losses) and main['recall']>=.35 and main['issued']>0 and main['error']<=.10
    print('gate',gate,'mean charge',mean(r['total'] for r in c))
if __name__=='__main__':
    p=R/'lock15.json'
    hashes={s:sha(Path(s).read_bytes()) for s in LOCK}
    if '--lock' in sys.argv:
        with p.open('x') as f:json.dump(hashes,f,indent=2)
    else:
        if hashes!=load(p):raise ValueError('lock mismatch')
        run()
