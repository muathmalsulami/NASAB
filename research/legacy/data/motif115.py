from cal105 import R,tags,np
from collections import defaultdict
import json
def groups():
    names=[]
    for n,rows in map(json.loads,open(R/'large52.jsonl')):
        names.extend([n.split('/')[0].lower()]*(2*len(rows)))
    return np.unique(names,return_inverse=True)[1]%5
def get(t):
    data=np.load(R/f'stream100_{t}.npz')
    a=data['x'].astype('int32')
    valid=(a[...,0]>0)&(a[...,1]<2)
    tkn=a[...,0]+(a[...,1]%2)*192
    pad=np.pad(tkn,((0,0),(0,0),(2,2)))
    ix=np.nonzero(valid)
    l2,l,v,r,r2=[pad[:,:,k:k+96][ix] for k in range(5)]
    codes=a[ix]
    # Only syntax classes, relative context, recurrence and anonymized identifier shapes.
    z=np.stack([v,v*384+l,v*384+r,l*384+r,(l*384+v)*384+r,(l2*384+l)*384+v,(r2*384+r)*384+v,
        v+384*(codes[:,6]+2*codes[:,7]+4*codes[:,8]+8*codes[:,2]),
        v+384*(codes[:,9]+4*codes[:,10]+16*codes[:,11]+64*codes[:,12])],1)
    y=data['y'][ix]
    return z,y,ix[0]*2+ix[1],len(a)
def fit():
    train=[f'train{j}' for j in range(34)]
    folds=groups()
    T=[];Y=[];F=[];offset=0
    for t in train:
        z,y,i,n=get(t)
        assert y.min()>=0
        T.append(z);Y.append(y);F.append(folds[offset+i//2]);offset+=n
    assert offset==len(folds)
    ids=np.concatenate(T);del T
    y=np.concatenate(Y);fold=np.concatenate(F)
    print(ids.shape,y.mean(),flush=True)
    rates=[]
    for j in range(ids.shape[1]):
        keys,idx=np.unique(ids[:,j],return_inverse=True)
        counts=np.bincount(idx*10+fold*2+y,minlength=len(keys)*10).reshape(-1,5,2)
        keep=counts.sum((1,2))>=8
        rates.append((keys[keep],counts[keep].astype('i')))
    np.savez_compressed(R/'rates115.npz',**{f'{k}{i}':value for i,pair in enumerate(rates) for k,value in zip(('key','counts'),pair)})
def project(z,y,ids,n,rates,fold=None):
    out=[]
    for j,(keys,counts) in enumerate(rates):
        v=z[:,j]
        k=np.searchsorted(keys,v).clip(max=len(keys)-1)
        obs=counts.sum(1)[k]
        if fold is not None:obs-=counts[k,fold[ids//2]]
        obs[keys[k]!=v]=0
        obs[obs.sum(-1)<8]=0
        totals=counts.sum(0)
        prior=totals.sum(0) if fold is None else totals.sum(0)-totals[fold[ids//2]]
        p=prior[...,1]/prior.sum(-1)
        logratio=np.log((obs[:,1]+25*p)/(obs[:,0]+25*(1-p)))-np.log(p/(1-p))
        out.append(logratio)
    a=np.stack(out,1)
    a=np.c_[a,a.mean(1),a.max(1),a.min(1)]
    b=np.zeros((2*n,a.shape[1]))
    hi=b.copy();lo=b.copy()
    np.add.at(b,ids,a);np.maximum.at(hi,ids,a);np.minimum.at(lo,ids,a)
    mean=b/np.bincount(ids,minlength=2*n).clip(1)[:,None]
    return np.c_[hi,lo,mean].reshape(n,2,-1).astype('f')
def loadrates():
    f=np.load(R/'rates115.npz')
    return [(f[f'key{i}'],f[f'counts{i}']) for i in range(9)]
def build():
    rates=loadrates()
    owner=groups();start=0
    for tag in [f'train{j}' for j in range(34)]+tags:
        z,y,ids,n=get(tag)
        train=tag.startswith('train')
        folds=owner[start:start+n] if train else None
        if train:start+=n
        else:assert (y==-1).all()
        data=project(z,y,ids,n,rates,folds)
        np.save(R/f'motif115_{tag}.npy',data)
    print(start,flush=True)
if __name__=='__main__':
    fit();build()
