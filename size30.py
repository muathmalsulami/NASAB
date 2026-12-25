from prepare30 import *

def size_features(r,paid):
    idx=r['ids'].index(candidate(r))
    lengths=np.asarray(r['lengths']).reshape(5,2)
    delta=lengths[0]-lengths[1+idx]
    info=[]
    for j,b in paid.items():
        sizes=np.array(r['catalog']['items'][j]['sizes'])
        before=sizes[idx];now=b-2048
        if now<512 or now>=32768:continue
        change=now-before
        scale=1+np.ptp(sizes)
        info.append([change,abs(change)/scale,abs(change)/before,
                    int(now not in sizes),min(abs(change-delta)),min(abs(now-sizes))])
    z=np.asarray(info).reshape(-1,6)
    changed=z[z[:,0]!=0]
    joint=np.r_[delta,changed[:,0]]
    def stats(x):
        if len(x)==0:return [0.]*8
        return [np.log1p(len(x)),np.log1p(np.abs(x[:,0]).sum()),np.log1p(x[:,1].max()),
                x[:,2].clip(0,2).mean(),x[:,3].mean(),np.log1p(x[:,4].min()),
                np.log1p(x[:,5].max()),np.mean(x[:,4]==0)]
    return np.r_[stats(changed),stats(changed[changed[:,3]>0]),
           abs(np.sign(joint).sum())/len(joint),abs(joint.sum())/(1+abs(joint).sum()),
           np.log1p(np.std(joint)),np.log1p(abs(delta[0]-delta[1])),
           np.log1p(abs(delta).sum()),len(changed)/(1+len(info))]

def sizes(rows,events):
    paid=[{} for r in rows]
    for i,j,k,b,g in events:paid[i][j]=b
    return np.stack([size_features(r,t) for r,t in zip(rows,paid,strict=True)])

if __name__=='__main__':
    with threadpool_limits(1):
        m=core()
        for j,r in enumerate(known()+[testrows()]):
            p=m[0].stage(design(r),0)['blend']
            cases,reader=inputs(r,p)
            for mode,rate in [('half',.06),('main',.12)]:
                states,cost,events,post=query(cases,reader,m[2],budget(cases,rate),'linear')
                np.testing.assert_allclose(logit(post.clip(.0001,.9999)),panel(j)[mode][:,9:12],atol=1e-6)
                np.save(R/f'bytes30_{mode}_{j}.npy',sizes(r,events))
            print(j,len(r),flush=True)
