from refine17 import refine,predict17,groups
from metrics17 import scores,bands,labels
from bench16 import LOCK as PREV
from bench14 import policies
from pilot15 import evaluate,write,R
from fetch09 import sha,load,Path,sys,json
from develop13 import report
import numpy as np
PRIMARY='static17'
LOCK=PREV+['PLAN17.md','bench17.py','metrics17.py','model17.py','refine17.py','broker17.py','collect17.py',
    'git17.py','hold17.json','deps17.json','results/prior17.json','results/fresh17.json','results/design17.csv',
    'results/refine17.csv','infer17.py','results/lock16.json']
def anonymous(r):
    out={k:r[k] for k in ('lengths','pairs','graphs','structure','past','joint','edits','distances')}
    out.update(ids=list('abcd'),context=[dict(matches=v['matches']) for v in r['context']])
    return out

def run(legacy):
    a,b,c=groups(True)
    print([(len(g),len(set(r['repo'] for r in g)),sum(bool(r['side']) for r in g),sum(r['parallel'] for r in g)) for g in (a,b,c)],flush=True)
    ranks=[];records=[];decisions=[]
    def rank(name,ids,s):
        ranks.extend(dict(model=name,**x) for x in bands(c,ids,s))
        for i,(r,p,v) in enumerate(zip(c,ids,s,strict=True)):
            records.append(dict(model=name,index=i,pred=p,score=float(v),correct=int(p==r['truth']),charge=r['total']))
    if legacy:
        for r,per,ids,accept,s in policies(a,b,c):
            name='legacy_'+r['model']
            decisions.append(dict(model=name,**{k:r[k] for k in ['cost','loss','issued','wrong','recall','error','missing_false']}))
            if r['cost']==5 and s is not None:rank(name,ids,s)
        tag='legacy'
    else:
        tag='new'
        m=refine(predict17(a,b,[anonymous(r) for r in c]))
        summary=[];prob=[]
        for name,p in m.items():
            ids,s=scores(c,p)
            rank(name,ids,s)
            summary.append(dict(model=name,**evaluate(c,p)[0]))
            for cost in (2,5,10):
                stats=evaluate(c,p,cost)[0]
                decisions.append(dict(model=name,cost=cost,**{k:stats[k] for k in ['loss','issued','wrong','recall','error','missing_false']}))
            for i,(r,v) in enumerate(zip(c,p,strict=True)):
                prob.append(dict(model=name,index=i,repo=r['repo'],commit=r['commit'],truth=r['truth'] or '',
                    ids='|'.join(r['ids']),**dict(zip(('p1','p2','p3','p4','absent'),v)),
                    proposal=ids[i] if 5*(1-s[i])<1-v[4] else '',charge=r['total']))
        write('scores17.csv',summary)
        write('probabilities17.csv',prob)
    for k,v in [('matched',ranks),('ranking',records),('decisions',decisions)]:write(tag+'_'+k+'17.csv',v)
    print(tag,len(decisions)//3,len(records)//len(c))
if __name__=='__main__':
    path=R/'lock17.json'
    digests={f:sha(Path(f).read_bytes()) for f in LOCK}
    if '--lock' in sys.argv:
        with path.open('x') as f:json.dump(digests,f,indent=2)
    else:
        if load(path)!=digests:raise ValueError('lock changed')
        run('--legacy' in sys.argv)
