from refine15 import *
def combine(models):
    blend=lambda name:models[name][:,:4]/np.maximum(1.e-300,models[name][:,:4].sum(axis=1,keepdims=True))
    def fuse(rank,absence):
        return np.column_stack([rank*(1-absence[:,None]),absence])
    for name,rank,head in [('control','average','separate'),('combined','hybrid','latent_bridge')]:
        v=(models[rank][:,4]+models[head][:,4])/2
        yield name,fuse(blend(rank),v)
        yield name+'_mix',(models[rank]+models[head])/2

def methods(a,b,c):
    m=dict(predicted(a,b,c))
    m.update(split_head(a,b,c))
    m.update(combine(m))
    return m
if __name__=='__main__':
    a,b,c=datasets()
    m=methods(a,b,c)
    table=[]
    for name,p in m.items():
        stats=evaluate(c,p)[0]
        table.append(dict(method=name,**stats))
    write('combined15.csv',table)
    for r in sorted(table,key=lambda x:x['nll'])[:8]:print(r['method'],*(round(float(r[k]),5) for k in ['nll','brier','absent_brier','loss','issued','wrong','recall']))
