from fit35 import *
from uncertainty26 import bootstrap
PRIMARY='blend'
def audit(tags):
    seen=set();owners=set()
    for tag in (*TRAIN,*DEV,4,7,*tags):
        r=learn33.groups[tag] if isinstance(tag,int) else hold30(tag)
        names=set(map(owner,r))
        blobs={v for row in r for v in row['digests']}
        assert not (names&owners or seen&blobs),tag
        seen.update(blobs);owners.update(names)
        if tag in tags:print(tag,len(r),len(names),flush=True)

def run(tags):
    learn33.init();audit(tags)
    m=Rank35().fit(TRAIN,True)
    old=learn33.Rank().fit(FOLDS,True)
    from learn32 import Rank as Rank32
    import learn32
    learn32.groups=learn33.groups
    older=Rank32().fit(FOLDS,True)
    cuts={}
    for rate in (.06,.12):
        x,y,d=merge35([4,7],rate)
        cuts[rate]={k:operating(s,y,d==1) for k,s in m.scores(x).items()}
    for tag in tags:
        rows=hold30(tag)
        x=np.load(R/f'primary{tag}.npy')
        stats=[]
        for mode in MODES28:
            rate=.06 if mode=='half' else .12
            r,z=select28(rows,{'x':x},mode)
            key=tag if len(r)==len(rows) else tag+mode
            if key!=tag:
                prepare(r,key);prep(r,key);rivals32.prepare(r,key)
            a,c=assemble(r,key,z['x'],rate)
            v,b=rivals32.acquire(r,key,rate,z['x'][:,0])
            s=m.scores(a)
            y,p=targets(r)
            cap=int(rate*UNIT*sum(len(t['context']) for t in r))
            for n,u in s.items():
                use=u>=cuts[rate][n]
                stats.append(dict(mode=mode,name=n,spent=c.sum(),cap=cap,matched=match(y,u,p,.35)['error'],
                   **assess(use,y,p,list(map(owner,r))),two=(use&~y&(labels(r)==2)).sum()))
            s.update({'33_'+k:w for k,w in old.scores(a[:,:414]).items()})
            s.update({'32_'+k:w for k,w in older.scores(np.c_[z['x'],v]).items()})
            np.savez_compressed(R/f'rank{tag}_{mode}.npz',**s,spent=c,spent32=b)
            write(f'new{tag}.csv',stats)
            print(tag,mode,'done',flush=True)

def score(tags,mode,with_prior=True):
    rows=[];scores=defaultdict(list)
    for tag in tags:
        rows.extend(select28(hold30(tag),{},mode)[0])
        with np.load(R/f'rank{tag}_{mode}.npz') as z:
            for n in z.files:
                if not n.startswith('spent'):scores[n].append(z[n])
        if with_prior:
            with np.load(R/f'scores{tag}_{mode}.npz') as z:
                for n in z.files:scores['old_'+n].append(z[n][:,0])
    y,p=targets(rows)
    scores={n:np.concatenate(a) for n,a in scores.items()}
    errors={k:match(y,s,p,.35)['error'] for k,s in scores.items()}
    best=min((k for k in errors if k!=PRIMARY),key=errors.get)
    print(tags,mode,len(scores),[(k,round(errors[k],5)) for k in (PRIMARY,'33_tight',best)])
    if mode!='main':return
    g,ids=np.unique(list(map(owner,rows)),return_inverse=True)
    draws=np.random.default_rng(35).multinomial(len(g),np.ones(len(g))/len(g),5000)
    def boot(k):return bootstrap(y,p,scores[k],ids,draws)
    a=boot(PRIMARY)
    print('interval',np.quantile(a,[.025,.975]))
    for k in dict.fromkeys(['33_tight','anchor',best]):
        print(k,np.quantile(boot(k)-a,[.025,.975]))
if __name__=='__main__':
    with threadpool_limits(1):
        if '--compare' in sys.argv:
            for t in (['35'],['35b'],['35','35b']):
                for mode in MODES28:score(t,mode)
        else:run(sys.argv[1:])
