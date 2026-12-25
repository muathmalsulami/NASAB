from clean90 import *
from all79 import All77
from utility70 import table70
from scipy.special import logsumexp as lse
def train91():
    # Estimate only from the training owners, with no holdout predictions.
    x,_,y,d,_,_=panel(TRAIN)
    u=np.concatenate([np.load(R/f'contrast50_{t}.npy')[:,0] for t in TRAIN])
    full=np.c_[x,u]
    cold=np.c_[x[:,:330],x[:,467:517],u]
    params={}
    for name,src in [('cold',cold),('main',full)]:
        scale=StandardScaler().fit(src)
        params[name+'mean']=scale.mean_;params[name+'std']=scale.scale_
        f=scale.transform(src).clip(-4,4)
        for depth in ([0] if name=='cold' else [0,2,3,4]):
            mask=d>0 if depth==0 else (d==1)|(d==depth)
            m=LogisticRegression(C=.002,max_iter=450 if name=='cold' else 500).fit(f[mask],y[mask])
            params[name+str(depth)]=np.r_[m.coef_[0],m.intercept_]
        if name=='main':
            gb=lgb.train(dict(PARAMS,objective='binary'),lgb.Dataset(f,label=y.astype(int)),num_boost_round=115)
            gb.save_model(str(R/'trees91.lgb'))
    tags=[f'train{i}' for i in range(34)]
    zz=np.load(R/'counter70.npz')
    assert zz['cap82']
    f,target=actions91(catalog(tags),zz['train'],True)
    fit=lgb.LGBMRegressor(n_estimators=110,num_leaves=24,learning_rate=.07,min_child_samples=160,n_jobs=4,verbosity=-1,random_state=70)
    fit.fit(f,np.minimum(target**2,6))
    fit.booster_.save_model(str(R/'value91.lgb'))
    np.savez(R/'linear91.npz',**params)
def actions91(cat,tab,train=False):
    features=[];targets=[]
    if not train:
        scores=np.zeros((len(cat),5,4))
        model=lgb.Booster(model_file=str(R/'value91.lgb'))
    for i in range(-1,4):
        for j in range(4):
            if i==j:continue
            mask=cat[:,j,0]>0
            if i>=0:mask&=cat[:,i,0]>0
            a=cat[mask,j];s=tab[mask,0]
            b=cat[mask,i] if i>=0 else a*0
            g=tab[mask,i+1] if i>=0 else s*0
            v=np.c_[a,b,s,g,s+g,(a[:,1]==b[:,1])&(b[:,0]>0)]
            if train:
                features.append(v)
                targets.append(tab[mask,index70(i,j)]-g)
            elif len(v):scores[mask,i+1,j]=model.predict(v,num_threads=2)
    return (np.concatenate(features),np.concatenate(targets)) if train else scores
def linear91(x,u):
    p=np.load(R/'linear91.npz')
    def apply(name,v,depths):
        z=((v-p[name+'mean'])/p[name+'std']).clip(-4,4)
        out=[]
        for depth in depths:
            w=p[name+str(depth)]
            out.append(z@w[:-1]+w[-1])
        return out,z
    cold=apply('cold',np.c_[x[:,:330],x[:,467:517],u],[0])[0][0]
    (a,*b),f=apply('main',np.c_[x,u],[0,2,3,4])
    gb=lgb.Booster(model_file=str(R/'trees91.lgb')).predict(f,raw_score=True,num_threads=1)
    return cold,.55*a-.25*lse(-np.stack(b),axis=0)+.2*gb
def norm91(path,center='center',scale='scale'):
    f=np.load(R/path)
    sc=StandardScaler()
    sc.mean_,sc.scale_=f[center],f[scale]
    return sc
def restore91(m,file):
    m.load_state_dict(torch.load(R/file,weights_only=True,map_location='cpu'))
    return m.eval().cuda()
@torch.no_grad()
def primary91(tags):
    g=[np.load(R/f'graphs41_{t}.npz')['x'] for t in tags]
    c=[np.load(R/f'contrast50_{t}.npy')[:,0] for t in tags]
    cold,lr=linear91(np.concatenate(g),np.concatenate(c))
    sc,mu,sd=scaler59()
    x,h=view73(tags,(norm91('norm73.npz'),mu,sd))
    norms=[]
    for key in (76,78):
        f=np.load(R/f'norm{key}.npz')
        norms.append((f['mean'],f['std']))
    z,_=load78(tags,norms)
    times=[];full=[];table=[]
    raw=support(tags)
    assert np.all(raw[:,:,1]==-1)
    ok=raw[:,:,2]>0
    assert np.all(raw[:,:,12:14][ok]<=np.log1p(LIMIT61)+1.e-6)
    e,valid,_=pack63(raw,norm91('stats82.npz','support','spread'))
    for seed in range(4):
        net=Temporal76(95)
        for epoch in (8,11,16):
            restore91(net,f'net76_{702+seed}_{epoch}.pt')
            times.append(torch.cat([net(a.float(),b,r[:,:,:95])[0] for a,b,r in zip(x.split(512),h.split(512),z.split(512))]).cpu().numpy())
        order=restore91(All77(),f'all79_{seed}_19.pt')
        full.append(torch.cat([order(b)[0] for b in z.split(512)]).cpu().numpy())
        m=restore91(Set65(),f'set65_{702+seed}.pt')
        table.append(table70(m,(x[...,:157],h,e,valid)))
    score=lr+.7*np.mean(times,0)+.2*np.mean(full,0)
    return cold,np.where(cold>=-2,score,cold),np.mean(table,0),e,valid
@torch.no_grad()
def predict91(tags):
    cold,score,table,e,valid=primary91(tags)
    meta=catalog(tags)
    values=actions91(meta,table)
    x,prices=size87(tags)
    results=[];start=0
    for t in tags:
        info=evidence64(t)
        idx=slice(start,start+len(info[0]))
        active=cold[idx]>=-2
        sizes=np.load(R/f'exposure{t}.npz')['data']
        reserve=((sizes[:,:,1]>0)*(5-4*sizes[:,:,0])*10240).sum(1)
        assert reserve.max()<=info[-1]-info[3][active].sum() and (reserve<=info[-2]).all()
        results.append(purchase87(score[idx],values[idx],meta[idx],info,x[idx],prices[idx],False,active))
        start=idx.stop
    paid,walk,seen,bill=map(np.concatenate,zip(*results))
    delta=np.zeros(len(score))
    for i,row in enumerate(paid):
        keys=np.flatnonzero(row)
        if len(keys):delta[i]=table[i,index70(keys[0] if len(keys)==2 else -1,keys[-1])]
    z,mask,_=dataset87(tags,norm91('norm87.npz','mu','std'))
    mask&=torch.as_tensor(seen,device='cuda')[:,:,None]
    paidok=valid&torch.as_tensor(paid,device='cuda')
    e=e.masked_fill(~paidok[:,:,None],0)
    z=z.masked_fill(~mask[:,:,:,None],0)
    meta[~walk,2:]=0
    inp=(z,mask,torch.as_tensor(table[:,0],device='cuda'),e,paidok,torch.as_tensor(meta,device='cuda'))
    out=[]
    for seed in range(4):
        for ep in (4,7,11):
            net=restore91(Clean90(),f'clean90_{seed}_{ep}.pt')
            out.append(torch.cat([clean90(net,*a)[1] for a in zip(*(v.split(512) for v in inp))]).cpu().numpy())
    gain=np.mean(out,0)
    return score+.75*delta+.2*gain,bill,paid,score,delta,gain
if __name__=='__main__':
    with threadpool_limits(1):
        train91()
        score,bill,paid,base,delta,gain=predict91(VALID)
    ref=np.load(R/'replay87_False.npz')
    y,d=panel(VALID)[2:4]
    print(metric(y,d,score),np.max(abs(base-ref['base'])),np.sum(paid!=ref['paid']),np.max(abs(delta-ref['delta'])),np.max(abs(gain-np.load(R/'dev90.npz')['scores'].mean((0,1))[1])),flush=True)
    np.testing.assert_array_equal(paid,ref['paid'])
    np.testing.assert_array_equal(bill,ref['bill'])
    np.savez_compressed(R/'dev91.npz',score=score,bill=bill,paid=paid,base=base,delta=delta,gain=gain)

