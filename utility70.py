from set65 import *
from itertools import combinations
PAIRS=list(combinations(range(4),2))
MASKS=[(i,) for i in range(4)]+PAIRS
@torch.no_grad()
def table70(m,data):
    m.eval()
    result=[]
    for x,h,r,ok in zip(*(v.split(640) for v in data)):
        x=x.float()
        store=[]
        handle=m.joint.register_forward_pre_hook(lambda mod,args:store.append(args[0]))
        s,b,t,a,c,post,u=m(x,h,r,ok)
        handle.remove()
        # Reuse primary evidence across the ten counterfactual acquisitions.
        e=m.encoding(r)
        logits=m.joint(store[0])
        ctx=(store[0]*logits.logsumexp(2).softmax(1).unsqueeze(2)).sum(1)
        core=ctx[:,None].expand(-1,4,-1)
        pre=m.ante(torch.cat([core,r[:,:,:9]],2))
        shift=post.log_softmax(2)-pre.log_softmax(2)
        gains=m.delta(torch.cat([core,e,shift],2))
        real=torch.cat([e,shift,gains],2)
        empty=torch.zeros_like(real)
        empty[:,:,:9]=r[:,:,:9]
        mask=torch.tensor([[j in a for j in range(4)] for a in MASKS],device='cuda')
        seen=mask[None]&ok[:,None]
        def evaluate(vec):
            z=vec[:,None].masked_fill(~seen[...,None],0)
            f=torch.cat([ctx[:,None].expand(-1,10,-1),z.sum(2),z.square().sum(2),seen.sum(2,keepdim=True)],2)
            return m.sethead(f)[:,:,0]
        delta=evaluate(real)-evaluate(empty)+(gains.squeeze(-1)[:,None]*seen).sum(2)
        result.append(torch.cat([s[:,None],delta],1))
    return torch.cat(result).cpu().numpy()
def cached70():
    file=R/'counter70.npz'
    if file.exists() and all((R/f'set65_{i}.pt').stat().st_mtime<file.stat().st_mtime for i in range(702,706)) and 'cap82' in np.load(file).files:
        with np.load(file) as f:return f['train'],f['dev']
    a,n,h,g=load52(34)
    x,h,sc=pack52(a,n,h,scaler59())
    del a
    r,ok,norm=pack63(support([f'train{j}' for j in range(34)]))
    val=sample65(VALID,norm)
    m=Set65().cuda()
    tr=[];de=[]
    for seed in range(702,706):
        m.load_state_dict(torch.load(R/f'set65_{seed}.pt',weights_only=True))
        tr.append(table70(m,(x,h,r,ok)))
        de.append(table70(m,val))
    t=np.mean(tr,0);v=np.mean(de,0)
    f=np.load(R/'dev65.npz')
    for i,a in enumerate(MASKS):
        j=(f['paid']==np.isin(np.arange(4),a)).all(1)
        np.testing.assert_allclose(v[j,i+1],f['out'].mean(0)[0,1,j],atol=.003)
    np.savez_compressed(file,train=t,dev=v,cap82=True)
    return t,v
def catalog(tags):
    return np.concatenate([np.load(R/f'catalog70_{t}.npz')['x'] for t in tags])
def index70(i,j):
    if i==-1:return j+1
    return 5+PAIRS.index(tuple(sorted((i,j))))
def values70(tr,de):
    def expand(cat,tab):
        arrays=[]
        for i in range(-1,4):
            for j in range(4):
                if i==j:continue
                use=cat[:,j,0]>0
                if i>=0:use&=cat[:,i,0]>0
                a=cat[use,j];s=tab[use,0]
                b=cat[use,i] if i>=0 else a*0
                g=tab[use,i+1] if i>=0 else s*0
                f=np.c_[a,b,s,g,s+g,(a[:,1]==b[:,1])&(b[:,0]>0)]
                gain=tab[use,index70(i,j)]-g
                arrays.append((use,f,gain,i,j))
        return arrays
    u=expand(catalog([f'train{i}' for i in range(34)]),tr)
    v=expand(catalog(VALID),de)
    x=np.concatenate([f for _,f,*rest in u])
    delta=np.concatenate([z for _,_,z,*rest in u])
    from lightgbm import LGBMRegressor
    fit=LGBMRegressor(n_estimators=110,num_leaves=24,learning_rate=.07,min_child_samples=160,n_jobs=4,verbosity=-1,random_state=70)
    fit.fit(x,np.minimum(delta**2,6))
    ans=np.zeros((len(de),5,4))
    for mask,f,z,i,j in v:
        if len(f):ans[mask,i+1,j]=fit.predict(f)
    return ans
if __name__=='__main__':
    tr,de=cached70()
    print(tr.shape,de.shape,flush=True)
    import time
    while not (R/'catalog70_train33.npz').exists():time.sleep(3)
    a=values70(tr,de)
    np.save(R/'values70.npy',a)
    print(a.max(),flush=True)

